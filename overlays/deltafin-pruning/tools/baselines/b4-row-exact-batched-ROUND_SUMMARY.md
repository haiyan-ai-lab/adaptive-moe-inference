# ROUND_SUMMARY — structural-68 B4 row-exact batched discovery

Status: **frozen exact-within-structural68 fixed-B4 throughput baseline**.

Three complete max-new=8 confirmation runs now pass every oracle, CUDA, cache,
and resource gate. Aggregate steady TPS is 0.214164, 0.193977 and 0.191876;
the frozen median is **0.193977 TPS**. See
`tools/baselines/structural68-b1-b4-frozen-ROUND_SUMMARY.md` for the matched B1
comparison and deployment split.

## Outcome

`K3_B4_ROW_EXACT_BATCHED=1` keeps one B4 model pass, one batch-shaped cache,
one streamed spine copy and one cross-row routed-expert union. It preserves the
B1 reduction shape only for operations proven batch-shape-sensitive:

- `torch.nn.functional.linear` projections;
- MLA score/value contractions;
- LM head row reduction.

It does **not** run four complete B1 forwards. KDA recurrence, RMSNorm,
AttnRes, MoE expert execution, route-order combine and cache state remain
batched. The earlier `K3_B4_ROW_STABLE=1` full-layer loop remains diagnostic
evidence only.

## Root cause

Operator KAT on GB10:

| operator | B4 vs concatenated B1 | max abs |
|---|---:|---:|
| RMSNorm H=7168 | bit exact | 0 |
| AttnRes 1/2/8 branches | bit exact | 0 |
| KDA output/state | bit exact | 0 |
| MoE route combine | bit exact | 0 |
| FP32 linear 2048x7168 | differs | 7.629e-5 |
| MLA attention score | differs | 9.537e-6 |

PyTorch selects different CUDA GEMM/einsum reduction plans for B=1 and B=4.
Small FP32 drift compounds through 68 blocks. It flipped the near-tied
encryption token (`4285` vs `2061`) without cross-row state corruption.

## Real-model evidence

### Duplicate encryption, max-new=2

Evidence: `bench-results/b4-row-exact-batched-smoke-20260804-r2`.

- all four rows: `[38815, 4285]`, exact independent B1 oracle;
- aggregate decode discovery: 0.32008 TPS (one measured step; not promotion
  evidence);
- cgroup peak 73.62 GiB, cgroup/process swap 0;
- global SwapFree declined about 324 MiB, so resource gate rejected this run.

### Mixed prompts, max-new=8, warmup=2

Evidence: `bench-results/b4-row-exact-batched-max8-20260804-r1`.

- 4/4 rows and 8/8 tokens exactly match independent structural-68 B1 oracles;
- aggregate steady TPS: **0.214164**;
- per-request steady TPS: 0.053541;
- prefill: 96.881 s; wall: 227.606 s;
- steady physical read approximation: 412,333,535,232 B / 20 emitted tokens
  = **20.617 GB/token**;
- cgroup peak: **77.099 GiB** under explicit 100 GiB cap;
- cgroup/process swap 0; global SwapFree increased; resource gate passes;
- CUDA: 536 calls, 180,096 routes, zero grouped fail-close/direct fallback;
- batch cache evidence: valid B=4 state on every active KDA/MLA layer.

### Row rotation, encryption moved to row 0

Evidence: `bench-results/b4-row-exact-batched-rotate0-20260804-r1`.

- all four rows match their independent B1 oracle for both tokens;
- encryption remains `[38815, 4285]` after moving from mixed row 3 to row 0;
- aggregate discovery TPS 0.214882, prefill 97.111 s;
- cgroup peak 72.134 GiB; cgroup/process swap 0; global SwapFree increased;
- CUDA active, zero grouped fail-close/sync fallback; batch cache valid.

Additional row-position evidence:

| encryption row | exact | aggregate discovery TPS | peak GiB | swap gates |
|---:|---:|---:|---:|---:|
| 0 | yes | 0.214882 | 72.134 | pass |
| 1 | yes | 0.219433 | 69.040 | pass |
| 2 | yes | 0.220974 | 66.436 | pass |
| 3 | yes (mixed max8) | 0.214164 | 77.099 | pass |

Evidence directories use `b4-row-exact-batched-rotate{0,1,2}-20260804-r1`;
the row-3 result is the mixed max8 run above. Duplicate-encryption also
matches all four rows. This falsifies row-position and batch-partner state
contamination for the frozen four-prompt oracle set.

### Chat quality gate: zh-daily

Independent B1 evidence:
`bench-results/prune68-b1-quality-zh-daily-20260804-r2`.

- authoritative chat/no-thinking template, 42 input tokens;
- complete one-sentence answer at 18 completion tokens, before the 32-token
  checkpoint: `洗手能减少感染传播，因为正确洗手可以去除手上的病原体，降低接触传播风险。`;
- semantic pass; no heading or meta reasoning; 33 Chinese characters versus
  requested 30 is recorded as a minor instruction-length deviation;
- TTFT 128.032 s, decode 0.098100 TPS, cgroup peak 44.261 GiB;
- CUDA active, cgroup/process swap 0, global SwapFree increased, resource
  gate passes.

B4 duplicate evidence:
`bench-results/prune68-b4-quality-zh-daily-20260804-r1`.

- all four rows match the independent B1 oracle for all 18 token IDs and full
  text; `exact_output_match=true` and no oracle mismatches;
- row-exact batched path remains one B4 pass: 1,224 passes, 16,434 batched
  linear sites / 65,736 row-preserving calls, 324 MLA sites;
- aggregate steady duplicate-prompt TPS 0.340615, per-request 0.085154;
  duplicate workload is quality/oracle evidence, not mixed-workload throughput
  promotion evidence;
- prefill 90.634 s, wall 290.798 s; steady physical read approximation
  809,243,344,896 B across 60 emitted tokens = 13.487 GB/token;
- CUDA active: 1,206 calls, 252,992 routes, zero fail-close/sync fallback;
- cgroup peak 31.381 GiB, process/cgroup swap 0, global SwapFree increased.

### Chat quality gate: en-daily

Independent B1 evidence:
`bench-results/prune68-b1-quality-en-daily-20260804-r1`.

- correctly explains that a second independent factor prevents a stolen
  password alone from being sufficient;
- 34 completion tokens / 31 words, so semantic quality passes but the
  requested 20-word bound is exceeded;
- all resource and CUDA gates pass.

B4 duplicate evidence:
`bench-results/prune68-b4-quality-en-daily-20260804-r1`.

- all four rows match the independent B1 oracle for 34/34 token IDs;
- aggregate steady 0.324176 TPS, per-request 0.081044;
- prefill 95.646 s, wall 502.670 s, cgroup peak 24.962 GiB;
- no fallback or process/cgroup swap.

### Chat quality gate: code-python

Independent B1 evidence:
`bench-results/prune68-b1-quality-code-python-20260805-r2`.
The first semantic-valid run is retained as invalid resource evidence because
global SwapFree declined; r2 repeats all 42 completion token IDs exactly and
passes every resource gate.

- answer correctly guarantees acquisition/release and automatic cleanup on
  leaving the `with` block, including when an exception occurs;
- 42 completion tokens, one complete sentence; 35 words versus requested 20
  is recorded as instruction-length deviation;
- TTFT 140.915 s, decode 0.097129 TPS, cgroup peak 75.128 GiB;
- CUDA active, cgroup/process swap 0, global SwapFree increased.

B4 duplicate evidence:
`bench-results/prune68-b4-quality-code-python-20260805-r1`.

- all four rows match the independent B1 oracle for all 42 token IDs;
- `exact_output_match=true`, no oracle mismatch, row-exact batched active;
- aggregate steady 0.330735 TPS, per-request 0.082684;
- prefill 91.427 s, wall 588.227 s; steady physical read approximation
  1,951,375,773,696 B across 156 emitted tokens = 12.509 GB/token;
- CUDA 2,814 calls / 351,616 routes, zero fail-close/sync fallback;
- cgroup peak 52.776 GiB, process/cgroup swap 0, global SwapFree increased.

### Chat quality gate: math-bayes

Independent B1 evidence:
`bench-results/prune68-b1-quality-math-bayes-20260805-r1`.

- concise, correct answer: `Bayes' theorem updates the probability of a hypothesis based on new evidence.`;
- 12 words / 15 completion tokens, within the 20-word contract;
- TTFT 134.859 s, decode 0.094763 TPS, cgroup peak 40.350 GiB;
- CUDA active, all resource gates pass.

B4 duplicate evidence:
`bench-results/prune68-b4-quality-math-bayes-20260805-r1`.

- all four rows match the independent B1 oracle for 15/15 token IDs;
- aggregate steady 0.334628 TPS, per-request 0.083657;
- prefill 89.895 s, wall 258.541 s;
- steady physical read approximation 626,094,772,224 B across 48 emitted
  tokens = 13.044 GB/token;
- CUDA 1,005 calls / 231,552 routes, no fail-close/sync fallback;
- cgroup peak 35.740 GiB, process/cgroup swap 0, global SwapFree increased.

### Chat quality gate: research-rct

Independent B1 evidence:
`bench-results/prune68-b1-quality-research-rct-20260805-r1`.

- semantic content passes: random assignment makes baseline group differences
  due to chance rather than systematic confounding and isolates treatment
  effect;
- strict instruction following fails: 50 completion tokens, about 43 words
  and two sentences versus one sentence of at most 20 words;
- this run is accepted only as the authoritative structural-68 exact oracle,
  not as a strict quality pass;
- TTFT 145.812 s, decode 0.095632 TPS, cgroup peak 39.978 GiB;
- CUDA active, all resource gates pass.

B4 duplicate evidence:
`bench-results/prune68-b4-quality-research-rct-20260805-r1`.

- all four rows match the independent B1 oracle for all 50 token IDs and full
  text; `oracle_output_match=true` and `exact_output_match=true`;
- aggregate steady 0.333124 TPS, per-request 0.083281;
- row-exact batched path remains active with batch size 4 and no fallback;
- cgroup peak 36.060 GiB, process/cgroup swap 0, global SwapFree unchanged.

### Chat quality gate: long-context

Independent B1 evidence:
`bench-results/prune68-b1-quality-long-context-20260805-r2`.

- identifies Ward B and the mechanism: training, bedside hand-rub placement
  and audits increase compliance and reduce transmission;
- one complete answer sentence with 19 substantive words; the added Markdown
  `Answer` heading is a minor format deviation;
- repeats r1 exactly for all 27 completion token IDs;
- TTFT 334.402 s, decode 0.096972 TPS, cgroup peak 90.270 GiB;
- process/cgroup swap zero; 120.7 MiB whole-system SwapFree movement is an
  advisory under the configured 512 MiB background-jitter tolerance.

B4 duplicate evidence:
`bench-results/prune68-b4-quality-long-context-20260805-r1`.

- all four rows match the independent B1 oracle for 27/27 token IDs;
- aggregate steady 0.321806 TPS, per-request 0.080451;
- prefill 323.833 s, wall 648.271 s, cgroup peak 72.149 GiB;
- row-exact batched active, cache batch shape valid, no fallback or swap;
- whole-system SwapFree increased.

Compared with full-layer row-stable B4 (0.170558 TPS), hybrid batched path is
**+25.57%**. Compared with earlier non-exact B4 median 0.219826 TPS, exactness
cost is about **2.58%**. Performance target `>=0.19 TPS` is met.

## PROMOTION GAPS

- duplicate, mixed and all row-position contracts passed;
- ragged input/EOS remains fail-closed, not implemented;
- six-domain chat exact-oracle coverage is complete: 6/6 semantic-valid B1
  outputs and 6/6 B4 duplicate runs match every independent B1 token; research
  remains a strict instruction-format failure and other minor length/heading
  deviations remain recorded;
- three rotated performance repetitions are incomplete;
- current row-wise projection dispatch is a bridge, not final grouped native
  CUDA implementation.

## AMPLIFICATION

- Coverage: 7,304 shape-sensitive projection sites and 144 MLA calls in the
  max8 run; avoiding four full decoder calls recovered 25.57% TPS.
- Remaining limiter: row-wise projection launch count (29,216 B1-shaped linear
  calls), routed-expert/storage supply, and per-request latency.
- Next PoC 1: grouped native FP32/packed-INT8 projection launch retaining each
  row's T1 reduction order. Promote only if oracle stays exact and aggregate
  TPS improves at least 5% over 0.214164.
- Next PoC 2: native row-stable MLA kernel or grouped cuBLAS calls. Stop if MLA
  stage time drops under 20% but end-to-end gain stays under 3%.
- Next PoC 3: independently qualified shared-resident/overlap combination.
  Combine only after both single variables pass; repeat three rotations.

Rollback: unset `K3_B4_ROW_EXACT_BATCHED`; structural-68 B1 remains latency
reference. Do not enable old ordinary B4 as exact.
