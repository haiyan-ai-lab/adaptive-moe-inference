# K3 chat quality smoke contract

## Scope

- Separate from `multi_prompt_spec_manifest.json` performance oracle suite.
- Every quality prompt uses `--chat --chat-no-thinking`; this calls K3's
  authoritative chat template with its supported `thinking=False` parameter.
  Raw completion is forbidden.
- Keep reply short: explicit one-sentence limit; `max-new=20`, complex prompt maximum `24`.

## Gate

1. Run one guarded T1 child per prompt under exact c0 with independently
   verified packed-LM-head/dequant configuration. Initial collection is not a
   `bench.py` comparison and has no automatic token oracle yet.
2. Freeze token IDs/text only after answer is semantically valid.
   For `--chat-no-thinking`, a generated K3 `</response>` control token is a
   stop delimiter, not assistant text; it remains only in emitted-token
   telemetry and is excluded from the frozen completion token IDs/text.
3. T1/T2 first comparison: one paired run per accepted prompt.
4. Expand to three rotated pairs only when TPS changes by >=3%, or quality/mechanism signal requires confirmation.

## Prompt set and semantic acceptance

Every item below is a separate `--chat`, one-run T1 collection. Do not use its
automatically captured token sequence as a quality oracle until the response
passes its listed semantic check.

| id | prompt | cap | acceptance |
|---|---|---:|---|
| `research-rct` | `Answer only, in one sentence of at most 20 words: How do randomized controlled trials reduce confounding?` | 20 | Random assignment balances known and unknown confounders between groups, isolating treatment effect. |
| `daily-cn` | `请用不超过30字的一句话解释：为什么洗手能减少感染传播？` | 20 | Mentions removing/killing pathogens or reducing transmission. |
| `code-python` | `Answer in one sentence using at most 20 words: What is the time complexity of binary search on a sorted array?` | 20 | States logarithmic time, `O(log n)`, and sorted-search context. |
| `math-bayes` | `Answer in one sentence using at most 20 words: What does Bayes' theorem update?` | 20 | Says prior belief/probability updates to posterior using evidence/data. |

Complex prompt cap is 24 only after documented rationale; do not default to
64, 128, or larger limits.

Default K3 chat rendering starts a thinking section. A 20-token cap can end
inside that section before any final answer. `--chat-no-thinking` is therefore
required for this bounded-answer quality suite; it is template mode selection,
not raw prompting or an approximate model change.

## Research acceptance oracle

`Answer in one sentence using at most 20 words: How do randomized controlled trials reduce confounding?`

Valid answer must state random assignment balances known and unknown confounders across groups, isolating treatment effect.

## Prohibitions

- No quality/pruning claim from raw-continuation outputs.
- No Top-K/expert/layer reduction in exact branch.
- Any fallback, output mismatch, OOM, swap growth, or protected MusicGen conflict rejects exact evidence.
