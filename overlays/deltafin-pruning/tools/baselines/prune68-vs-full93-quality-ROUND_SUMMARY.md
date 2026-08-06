# ROUND_SUMMARY — structural-68 versus full-93 chat quality

Status: **6/6 domains measured; small-suite conclusion available**.

Contract: same prompt, authoritative chat/no-thinking template, one
`max-new=50` pass with 8/16/32/50 checkpoints. Compare B1 against B1; B4
aggregate throughput is excluded. Token differences are expected and are not
quality failures by themselves.

## zh-daily

Evidence:

- structural-68: `bench-results/prune68-b1-quality-zh-daily-20260804-r2`;
- full-93: `bench-results/full93-b1-quality-zh-daily-20260804-r1`.

Outputs:

- 68: `洗手能减少感染传播，因为正确洗手可以去除手上的病原体，降低接触传播风险。`
- 93: `洗手能去除手上的病原体，减少其通过接触传播到口鼻或他人的机会。`

Both answers satisfy the semantic rubric: removing pathogens reduces contact
transmission. No material factual or reasoning-quality difference observed in
this item. Full-93 is more instruction-efficient: 29 Chinese characters and
17 completion tokens; structural-68 uses 33 characters and 18 tokens.

| metric | structural-68 | full-93 | 68 relative to 93 |
|---|---:|---:|---:|
| TTFT | 128.032 s | 191.796 s | -33.25% |
| decode TPS | 0.098100 | 0.069972 | +40.20% |
| total | 311.546 s | 434.782 s | -28.34% |
| physical read approximation | 1,229,544,779,776 B | 1,770,042,413,056 B | -30.54% |
| physical read/output token | 64.713 GB | 98.336 GB | -34.19% |
| cgroup peak | 44.261 GiB | 27.735 GiB | not causal; page-cache variance |

Both runs: CUDA active, no fallback, cgroup/process swap 0, global SwapFree
non-decreasing, 100 GiB cap.

## en-daily

Evidence:

- structural-68: `bench-results/prune68-b1-quality-en-daily-20260804-r1`;
- full-93: `bench-results/full93-b1-quality-en-daily-20260804-r1`.

Outputs:

- 68: `Two-factor authentication is safer than a password alone because it requires two independent proofs of identity, making it much harder for attackers to compromise an account using only a stolen password.`
- 93: `Two-factor authentication adds a second verification step, making unauthorized access harder even if your password is compromised.`

Both correctly explain that a second independent factor prevents one stolen
password from being sufficient. No material factual difference. Full-93 has
materially better instruction following: 17 words / 20 completion tokens,
within the requested 20-word bound. Structural-68 uses 31 words / 34 tokens.

| metric | structural-68 | full-93 | 68 relative to 93 |
|---|---:|---:|---:|
| TTFT | 139.815 s | 205.884 s | -32.09% |
| decode TPS | 0.096109 | 0.070481 | +36.36% |
| total | 493.627 s | 489.684 s | +0.81% |
| physical read approximation | 2,144,207,958,016 B | 2,035,483,275,264 B | +5.34% |
| physical read/output token | 61.263 GB | 96.928 GB | -36.80% |
| cgroup peak | 29.485 GiB | 25.326 GiB | not causal; page-cache variance |

Total time and total read do not show the per-token speed advantage because
structural-68 generated 14 extra completion tokens. Both resource gates pass.

## code-python

Evidence:

- structural-68: `bench-results/prune68-b1-quality-code-python-20260805-r2`;
- full-93: `bench-results/full93-b1-quality-code-python-20260805-r1`.

Outputs:

- 68: `A Python context manager guarantees that resources are properly acquired and released, and that cleanup actions (like closing files or database connections) are automatically executed when exiting the with block, even if an exception occurs.`
- 93: `It guarantees that cleanup code (like closing files or releasing locks) runs automatically when exiting the block, even if an exception occurs.`

Both satisfy the substantive rubric: cleanup runs on block exit, including
exception paths. No material correctness difference. Full-93 is more concise:
22 words / 26 completion tokens versus structural-68 35 words / 42 tokens;
both slightly exceed the requested 20-word bound, but 93 is much closer.

| metric | structural-68 | full-93 | 68 relative to 93 |
|---|---:|---:|---:|
| TTFT | 140.915 s | 191.794 s | -26.53% |
| decode TPS | 0.097129 | 0.069819 | +39.11% |
| total | 573.389 s | 564.233 s | +1.62% |
| physical read approximation | 2,371,232,149,504 B | 2,377,591,836,672 B | -0.27% |
| physical read/output token | 55.145 GB | 88.059 GB | -37.38% |
| cgroup peak | 75.128 GiB | 43.582 GiB | not causal; page-cache variance |

Again, extra structural-68 tokens erase its per-token speed advantage for
short-answer wall time. Both resource gates pass.

## math-bayes

Evidence:

- structural-68: `bench-results/prune68-b1-quality-math-bayes-20260805-r1`;
- full-93: `bench-results/full93-b1-quality-math-bayes-20260805-r1`.

Both produce exactly the same 15 completion token IDs and text:
`Bayes' theorem updates the probability of a hypothesis based on new evidence.`
This is bit-identical output evidence, not merely semantic equivalence.

| metric | structural-68 | full-93 | 68 relative to 93 |
|---|---:|---:|---:|
| TTFT | 134.859 s | 187.558 s | -28.10% |
| decode TPS | 0.094763 | 0.071434 | +32.66% |
| total | 293.172 s | 397.567 s | -26.26% |
| physical read approximation | 1,096,084,410,368 B | 1,522,121,105,408 B | -27.99% |
| physical read/output token | 68.505 GB | 95.133 GB | -27.99% |
| cgroup peak | 40.350 GiB | 40.220 GiB | +0.32% |

Both resource gates pass.

## research-rct

Evidence:

- structural-68: `bench-results/prune68-b1-quality-research-rct-20260805-r1`;
- full-93: `bench-results/full93-b1-quality-research-rct-20260805-r1`.

Outputs:

- 68: `Randomized controlled trials reduce confounding by randomly assigning participants to treatment or control groups, ensuring that any differences between groups at baseline are due to chance rather than the variable being studied. This helps isolate the effect of the treatment, making the results more reliable`
- 93: `Randomization distributes known and unknown confounders evenly across groups, isolating the treatment’s causal effect.`

Both answers contain the same scientifically correct core: randomization
balances confounders across groups and isolates treatment effect. No large
factual or causal-reasoning difference appears in this item. Instruction
following differs materially: full-93 answers in one concise sentence (about
16 words / 22 completion tokens), while structural-68 reaches the 50-token cap,
uses two sentences and about 43 words. Structural-68 therefore fails the strict
one-sentence/20-word contract even though its semantic answer is valid.

| metric | structural-68 | full-93 | 68 relative to 93 |
|---|---:|---:|---:|
| TTFT | 145.812 s | 191.990 s | -24.05% |
| decode TPS | 0.095632 | 0.070478 | +35.69% |
| total | 658.264 s | 489.993 s | +34.34% |
| physical read approximation | 2,941,052,526,592 B | 2,064,476,082,176 B | +42.46% |
| physical read/output token | 58.821 GB | 93.840 GB | -37.32% |
| cgroup peak | 39.978 GiB | 40.161 GiB | -0.46% |

Extra structural-68 output more than erases its TTFT/decode advantage: it is
slower and reads more in total for this short-answer contract. Both runs pass
CUDA and zero-swap resource gates.

## long-context

Evidence:

- structural-68: `bench-results/prune68-b1-quality-long-context-20260805-r2`;
- full-93: `bench-results/full93-b1-quality-long-context-20260805-r1`.

Outputs:

- 68: `**Answer:** Ward B most likely reduced infections by improving hand-hygiene compliance through staff training, dispenser placement, and weekly audits.`
- 93: `Ward B’s bedside alcohol hand-rub dispensers with training and weekly audits most likely reduced infections by increasing hand-hygiene compliance, thereby reducing pathogen transmission between staff and patients.`

Both identify the correct intervention and mechanism. Structural-68 is more
concise in this item: 19 substantive words / 27 completion tokens versus
full-93 28 words / 38 tokens. It adds an unnecessary Markdown heading, while
full-93 exceeds the requested 20-word limit. This item disproves a simple
claim that structural-68 is always more verbose.

| metric | structural-68 | full-93 | 68 relative to 93 |
|---|---:|---:|---:|
| TTFT | 334.402 s | 480.149 s | -30.35% |
| decode TPS | 0.096972 | 0.070262 | +38.01% |
| total | 612.874 s | 1021.039 s | -39.98% |
| physical read approximation | 1,942,131,605,504 B | 3,590,317,740,032 B | -45.91% |
| physical read/output token | 69.362 GB | 92.059 GB | -24.66% |
| cgroup peak | 90.270 GiB | 71.490 GiB | not causal; page-cache variance |

Both runs have CUDA active and process/cgroup swap zero. Structural-68's
120.7 MiB whole-system SwapFree movement is below the configured 512 MiB
background-jitter tolerance.

## Six-domain conclusion

- Structural-68 preserves the required core semantics in all 6/6 sampled
  domains; no large factual, causal-reasoning or long-context comprehension
  collapse was observed. Math is token-identical across 68 and 93.
- Instruction following is less stable, not uniformly worse. Full-93 is much
  more concise on English daily, Python and RCT prompts; structural-68 is more
  concise on the long-context prompt; Chinese daily is close. Concision alone
  is not the quality target: several longer answers add useful mechanisms,
  examples or scope rather than pure repetition.
- Across all six completions, structural-68 emits 186 completion tokens versus
  137 for full-93, about 35.8% more. This is material aggregate verbosity even
  though one domain reverses direction.
- Structural-68 aggregate suite TTFT is 29.35% lower, median decode TPS is
  37.19% higher, total wall time is 13.38% lower, and total physical-read
  approximation is 12.24% lower despite the extra tokens.

Conclusion scope is this fixed six-item smoke suite only. Structural-68 is a
strong approximate speed/quality Pareto candidate, not proof of equivalence to
full-93. Future ranking prioritizes correctness, concept coverage and causal
chain, then asks whether extra tokens add information. Raw brevity and format
deviation are secondary unless they waste tokens without adding utility.

## Layer localization for answer concision

Current evidence localizes a mask interaction; it does not prove one
"concision layer".

- The validated 72-layer mask is a strict superset of the 68-layer mask. The
  only additional skips in 68 are layers `13,14,16,61`.
- On the same 10-token code prompt, 72 finishes `Python's with statement
  ensures proper resource cleanup`, while 68 ends mid-clause at `ensures that
  resources are`.
- On the same 10-token science prompt, 72 finishes `Randomization balances
  unknown confounders across treatment groups`, while 68 ends at
  `balancing known and unknown`.
- Hidden-delta calibration ranks layer 13 at 89/93 and layer 61 at 84/93 by
  relative residual change; layers 14 and 16 rank 44/93 and 28/93. Hidden
  delta is not semantic causality, but it makes 13 and 61 the first restore
  candidates.
- The blocks skipped by both 72 and 68 are less likely to be the sole cause,
  because 72 remains concise on these two prompts. Interactions remain
  possible.
- Removing 33+53 from 68 (66 active) gives a concise code answer but a verbose
  science answer, so that pair is not a general concision controller.
- Removing 74+75 causes a wrong Python answer; those layers affect correctness
  and are not safe brevity knobs.
- A separate 84-layer mask produces a complete concise code answer. Reduced
  depth alone therefore does not explain verbosity; layer selection matters.

Optional causal funnel: restore only 13, restore only 61, then restore both on
top of the fixed 68 mask. This is no longer priority work merely to shorten
answers. Run it only if future samples show that extra tokens add no useful
coverage or materially hurt total cost. Any evaluation must score information
coverage per token, not completion length alone. Keep this approximate-only;
exact full-93 defaults remain unchanged.
