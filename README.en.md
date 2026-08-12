<h1 align="center">Adaptive MoE Inference for Kimi K3</h1>

<p align="center"><strong>Expert streaming for models larger than memory, reversible runtime profiles, and reproducible evidence</strong></p>

<p align="center">
  <a href="README.md"><img alt="Simplified Chinese README" src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-README-57606a?style=flat"></a>
  <a href="README.en.md"><img alt="English (current)" src="https://img.shields.io/badge/English-Current-1f6feb?style=flat"></a>
</p>

<p align="center">
  <img alt="Kimi K3 checkpoint c5d1dd4" src="https://img.shields.io/badge/Kimi_K3-c5d1dd4-24292f?style=flat-square">
  <img alt="Current measured reference: NVIDIA GB10 x1" src="https://img.shields.io/badge/Current_Measured_Reference-1x_NVIDIA_GB10-76b900?style=flat-square">
  <img alt="CUDA 13.0" src="https://img.shields.io/badge/CUDA-13.0-76b900?style=flat-square">
  <img alt="PyTorch 2.11.0 plus cu130" src="https://img.shields.io/badge/PyTorch-2.11.0%2Bcu130-ee4c2c?style=flat-square">
  <a href="LICENSE"><img alt="Apache 2.0 License" src="https://img.shields.io/badge/License-Apache--2.0-57606a?style=flat-square"></a>
</p>

<p align="center"><strong>2.78T Parameters</strong> · 93 Layers · 896+2 Experts · Top-16 Routing</p>

---

This project targets large MoE models such as Kimi K3 whose weights are much larger than device memory, publishing route-driven expert streaming, reversible runtime profiles and reproducible evidence. **The core method is not limited to a single machine class**; the currently published implementation and measurements are based on NVIDIA GB10 and CUDA, and the first platform measured end to end is a GB10 device with 128 GB of unified memory, on which this **2.78T-parameter model activating 104.2B per token** executes the complete 93-layer path, keeping 896 routed experts, 2 shared experts and Top-16 routing.

At roughly 1.56 TB, the weights are more than ten times device memory, so inference is not a matter of "fitting the model into VRAM" but of **route-driven expert streaming beyond device memory**, between unified memory and NVMe. This repository publishes the implementation, its validation status, measured comparisons and rollback boundaries; the next stage will extend validation to H200, H20 and further compute platforms.

## Technical highlights and distinctive mechanisms

### 1. Route-driven expert streaming beyond device memory

Fetch the experts selected for each token from NVMe and pipeline storage reads, memory transfer and computation.

- **Current status**: about 1.56 TB of weights ran end to end on a 128 GB unified-memory device, with the 93-layer full profile keeping 896+2 experts and Top-16 routing.

### 2. The 93-layer full profile and the 68-layer pruned profile

The 93-layer full profile and the 68-layer pruned profile share one checkpoint, switch at runtime and never delete weights; the 68-layer pruned profile is an approximate runtime profile.

- **Current status**: both profiles are measured across 36 single-stream runs in total; the 68-layer mask proves itself arithmetically — active layer calls equal 68 × emitted tokens, closing exactly on all 24 runs.

### 3. Shared-expert residency

Keep the shared experts used by every layer in memory to avoid repeated reads.

- **Current status**: [component-level measurements on the structurally complete path](overlays/deltafin-exact/tools/baselines/full93-shared-resident-ROUND_SUMMARY.md) pass short-output token-identical checks, with broader quality validation continuing.

### 4. Fixed-length four-request batching with row-wise exactness

Four requests share spine and expert reads while each row is checked against its single-request output.

- **Current status**: [three confirmation runs](overlays/deltafin-pruning/tools/baselines/structural68-b1-b4-frozen-ROUND_SUMMARY.md) all passed 4/4 row-wise token-identical checks and every resource gate, and the path is frozen as a reproducible route for fixed-length batch workloads.

### 5. Exact structural68 + K3-DSpark speculative decoding

DSpark proposes candidate tokens first, while structural68 performs the final
verification. Candidates that fail verification are not emitted.

- In the 8- and 64-token comparisons, enabling DSpark preserved every output
  token ID; the 32-token internal audit/replay-oracle gate also passed.
- Across three qualified 64-token pairs on the
  [published fixed math prompt](evaluation/prompts/math-short.prompt.txt),
  decode throughput improved by **12.6%–17.8%**.
- The path is disabled by default. Use the release runner to reproduce the
  performance result; manual runs must set `K3_SPEC_AUDIT=0`, otherwise
  diagnostic auditing reduces the measured speed.

Exactness here is relative to the structural68 baseline, not equivalence to
Full93, and the performance range is not a universal claim across prompts. See
the [v0.4 report](reports/v0.4/python-structural68-dspark.md#english-summary)
for the complete scope and limitations.

## Technical baselines and measured improvements

**The 93-layer full profile → the 68-layer pruned profile**, on the same hardware, weights and protocol v2. Two statistical framings side by side:

| Statistical framing | Sample | Decode throughput | Time to first token | Process-accounted storage-read proxy/token |
|---|---|---:|---:|---:|
| Ratio of per-profile medians | 12 + 24 single-stream runs | +37.2% | -27.8% | -31.2% |
| Median paired change | the 12 requests answered by both profiles | **+37.33%** (higher on 12/12) | **-29.95%** (lower on 12/12) | **-30.81%** (lower on 11/12) |

These two rows are two ways of measuring, not one number stated twice: the first takes each profile's own median and compares them, while the second pairs question by question over only those requests both profiles answered, then takes the median change.

In addition, **the 68-layer pruned profile's fixed-length four-request execution versus its own single-request path**: aggregate throughput improves by 103.5% and the process-accounted storage-read proxy per output token falls by 57.9%, while per-request throughput falls by about 49% — that is, per-token latency nearly doubles. The component-level baseline for shared-expert residency belongs to the official-mechanism results and appears in the next section.

> Validation scope: all results in this section come from same-environment tests in the current GB10 reference environment.

## Comparison against the official K3 report mechanisms

The mechanisms covered in the official Kimi K3 technical report are mapped item by item to their local validation status: measured directions carry results and trade-offs, and unmeasured ones are listed as future plans.

| Official mechanism | Local validation status | Conclusion |
|---|---|---|
| Shared expert overlap | With about 11.324 GiB of resident memory, residency raises decode throughput by 10.27%, lowers the process-accounted storage-read proxy/token by 17.31% and preload wait by 36.15%; side-stream overlap is neutral to harmful | Adopt residency, reject overlap |
| FlashKDA chunkwise prefill | Micro-benchmark speedups of 41.85×/78.10×/101.45× at T=32/128/512, but output diverges from the current FP32 recurrence | Reject for the exact path; retain as a long-context candidate |
| WarpDecode token-centric MXFP4 | All bitwise exactness gates pass, but measured warp8 speedup is only 1.045× | Stop before layout conversion; do not produce a 1.45 TB offline-permuted copy |
| KDA-aware prefix cache | Single-prefix 93-layer validation reports about 1.57× and TTFT about -36% | Extend to multiple prefixes, sparse checkpoints and service-level caching |
| Latent router / AttnRes fusion | Not yet measured locally | Queued after WarpDecode; stop if the cumulative end-to-end estimate falls below 5% |
| EAGLE-3 / MTP draft | The official checkpoint has `num_nextn_predict_layers=0` and no official companion draft weights; a community K3-DSpark checkpoint is integrated separately with structural68 | Official MTP remains blocked; community DSpark is reported as a distinct, default-off exact speculative path |
| MXFP8 activations | Conflicts with the current FP32 exactness contract | Approximate branch only |

The full mapping and its supporting rationale are in the [official-report optimization map](overlays/deltafin-exact/tools/baselines/k3-official-report-optimization-map.md).

## Platform and hardware adaptation

1. **No single machine is the boundary**: route-driven expert streaming, reversible runtime profiles and the resource-gate protocol constrain the weight-supply path and the way correctness is verified, and can be re-parameterized across different memory hierarchies and interconnects; the published implementation is CUDA-based, and moving to another accelerator requires the corresponding operator ports.
2. **First measured reference**: this release completes deployment, tuning and end-to-end measurement on an NVIDIA DGX Spark (one GB10, 128 GB unified memory); it is the first measured reference platform, not the project boundary.
3. **Platform expansion roadmap**: the project will progressively extend adaptation and validation to NVIDIA H200, H20, additional NVIDIA GPUs, and China-developed GPU/NPU platforms under a consistent methodology for environment, correctness, performance and resource evaluation.
4. **China-developed compute adaptation**: the project welcomes access to China-developed GPU/NPU environments, and hardware vendors, system-software teams and community contributors are welcome to submit an Issue or Pull Request (PR) for operator ports and optimization validation.

## Detailed protocols and supporting evidence

### 1. Single-stream baseline and resource gates

Summary of **36 single-stream runs** under protocol v2.

| Profile | Valid runs | Median TTFT | Median decode | Median process-accounted storage-read proxy/output token |
|---|---:|---:|---:|---:|
| 93-layer full profile (896+2 experts, Top-16) | 12 | 212.7 s | 0.0699 token/s | 71.3 GiB |
| 68-layer pruned profile | 24 | 153.5 s | 0.0959 token/s | 49.0 GiB |

- All 36 runs **passed every resource gate**, with zero cgroup and process swap throughout and zero CUDA MoE synchronous fallbacks.
- Hard memory ceiling of 100 GiB (`MemoryMax=100G`, `MemorySwapMax=0`); no OOM event.
- The two profiles have median process-accounted storage-read proxies of 71.3 and 49.0 GiB per emitted token. Together with expert-fetch waits, expert-weight supply and the I/O path remain the highest-value throughput levers.

The 68-layer runtime layer mask proves itself arithmetically: active layer calls equal 68 × emitted tokens, closing exactly on all 24 runs.

### 2. Profile selection

The 93-layer full profile is the structurally complete reference; the 68-layer pruned profile is an explicitly selected approximate profile for efficient operation and deployment exploration.

In the independent depth-selection protocol, cutting to 84 layers delivers about +9.91%, and cutting to 68 reaches **+35.75% with the process-accounted storage-read proxy/output token down 31.23%**. The subsequent three paired single-stream 68-versus-66 runs improved median decode throughput by 3.27%; a separate fixed four-way [B4 approximate discovery](overlays/deltafin-pruning/tools/baselines/max-throughput-66-b4-ROUND_SUMMARY.md#result) measured 2.34%. The protocols differ, and neither result passed the 5% promotion gate, so the 68-layer pruned profile remains the current balance point. Paired results are given under "Technical baselines and measured improvements" above.

How often the cgroup memory peak reaches the ceiling differs too: the 93-layer full profile touched the 100 GiB ceiling on all 12 runs; the 68-layer pruned profile touched it on 18 of 24 and bottomed out at 87.4 GiB.

### 3. Fixed-length four-request batching

The publicly frozen path uses the 68-layer pruned profile, fixed-length four-request execution and a short-output protocol. Four requests share one weight read, reducing the process-accounted storage-read proxy/output token from 58.5 GB to 24.6 GB; in every repeat, 4/4 rows remain token-identical to their corresponding 68-layer single-stream reference outputs. Row-exactness is defined against the 68-layer pruned profile, which remains approximate relative to the 93-layer full profile; the per-request latency cost positions this path for batch workloads rather than interactive chat.

This path completed three valid confirmation runs with aggregate throughput spanning 0.192–0.214 token/s. The two rotated results were about 9–10% below the unrotated result, and that variance is retained in the public range. The full contract and repeat records are in the [frozen summary](overlays/deltafin-pruning/tools/baselines/structural68-b1-b4-frozen-ROUND_SUMMARY.md) and the [row-exact summary](overlays/deltafin-pruning/tools/baselines/b4-row-exact-batched-ROUND_SUMMARY.md).

### 4. structural68 + K3-DSpark

P0 is the existing Python structural68 row-INT8 path; P1 is the same target
with the optional native K3-DSpark bridge enabled. K3-DSpark proposes tokens,
while the structural68 target remains the only authority that may emit them.

The 8- and 64-token P0/P1 comparisons passed token-ID exactness, and the
32-token internal audit/replay-oracle gate passed. In three qualified 64-token
pairs on the [published fixed prompt](evaluation/prompts/math-short.prompt.txt),
P1 remained token-identical to P0 and improved decode throughput by
**12.6%–17.8%**. Reproducing this figure requires the release runner or an
explicit `K3_SPEC_AUDIT=0`. This is exactness relative to structural68, not
Full93 quality equivalence or a universal speedup claim across prompts. See the
[v0.4 report](reports/v0.4/python-structural68-dspark.md#english-summary).

## Quality validation

Current quality checks use the GB10 reference environment and a short-question sample oriented toward everyday use.

The full 93-layer path was checked question by question in the current same-question sample. Its core answer conclusions broadly align with the official cloud service, demonstrating stable local inference quality within the present validation scope.

The 68-layer pruned profile shows strong potential in the current short-question checks. Its main observed tendency is to produce fuller, longer answers: a median of 119 tokens on matched questions versus 53 for the full profile, with further response-convergence improvements on the roadmap.

This release does not publish quality-evaluation materials or per-question results; a publicly reproducible quality suite is future work.

## Model checkpoint

- **Checkpoint**: Moonshot AI's official [`moonshotai/Kimi-K3`](https://huggingface.co/moonshotai/Kimi-K3/tree/c5d1dd4c428bd1ce8b88c5044f3b6ccde9e3b721)
- **Revision**: [`c5d1dd4c428bd1ce8b88c5044f3b6ccde9e3b721`](https://huggingface.co/moonshotai/Kimi-K3/commit/c5d1dd4c428bd1ce8b88c5044f3b6ccde9e3b721)
- **Weight format**: 96 Safetensors shards (about 1.56 TB); routed experts retain the official MXFP4 representation, while the resident spine is converted to packed INT8 for local execution.
- **Runtime profile**: the 68-layer pruned profile is a runtime configuration, not a separate checkpoint or fine-tuned model.

## Current reference environment and environment lock

The following is the current GB10 reference environment; the 93-layer full profile and the 68-layer pruned profile use the same environment lock:

| Component | Measured version |
|---|---|
| System | Ubuntu 24.04.4 LTS · Linux 6.17.0-1029-nvidia · aarch64 |
| Accelerator | NVIDIA GB10 ×1 · Compute Capability 12.1 · 128 GB unified memory |
| NVIDIA stack | Driver 580.173.02 · CUDA Toolkit 13.0.3 · NVCC 13.0.88 |
| Python stack | CPython 3.12.3 · PyTorch 2.11.0+cu130 · cuDNN 9.19.0 |
| Toolchain | GCC/G++ 13.3.0 · glibc 2.39 · CUDA targets `sm_121` + portable `sm_75` |

Core dependency versions, SOABI, CUDA runtime and source-tree hashes are pinned in [`environment-lock.json`](environment-lock.json). Point `DELTAFIN_PYTHON` to the target virtual environment, then run the offline, read-only verifier:

```bash
"$DELTAFIN_PYTHON" tools/verify_environment.py
```

## Model structure and optimization constraints

In Kimi K3's official configuration the MoE latent dimension `routed_expert_hidden_size` is `3584`, exactly half the hidden dimension of `7168`, while a single expert's intermediate dimension `moe_intermediate_size` is `3072`: the model projects down to half width before running a larger expert pool there, and `896-choose-16` still leaves sparsity at `1/56`. Doubling the expert count therefore does not imply free redundancy to cut — a constraint that bounds what pruning can be expected to deliver.

## Future work and expected headroom

The table below gives the **measured basis** and the **expected headroom** for each direction. Directions not yet measured are given a method and a decision criterion rather than a number.

| Direction | Measured basis | Expected headroom and techniques |
|---|---|---|
| Expert delivery and read reuse | Both shared-expert residency and fixed four-request sharing are measured positive; the latter cuts the process-accounted storage-read proxy/token to 24.6 GB | Single-stream read proxy/token still sits at 49.0–71.3 GiB, and batching already proves one weight read can be amortized across requests; continue with expert prefetch and read-to-compute pipelining |
| KDA state and long context | Single-prefix prefix caching is measured positive (see the comparison table above) | Extend to multiple prefixes, sparse turn checkpoints, read-only snapshots and multi-session LRU, while continuing to evaluate FlashKDA |
| Dynamic batching | Fixed-length four-request aggregate throughput +103.5% | Assess how much of that gain survives variable-length requests, dynamic admission and independent termination |
| Multi-token generation | The official checkpoint ships no MTP draft weights; community K3-DSpark has passed the structural68 8/32/64 exactness gates and three qualified pairs | Expand prompt, long-context and service coverage; evaluate official MTP/EAGLE-3 separately if compatible weights become available |
| Operators and kernels | FlashKDA and WarpDecode measurements are in the comparison table above | Neither measured route yet satisfies the exactness contract and the end-to-end promotion gate at once, so they currently rank below supply-side optimization |
| Quality and reproducibility | Currently only internal short-question sampling | Extend long-context and multi-turn validation, publish a reproducible quality suite, and add repeated-run and variance reporting |

**Promotion gate and target**: a candidate should generally deliver at least 5% repeatable end-to-end improvement while passing output validation, no-swap, no-OOM, no-silent-fallback and rollback requirements; supply-side directions target double-digit gains. Gains measured under different protocols are not additive.

## Repository layout

- [`overlays/`](overlays/): exact, pruning and native structural68 source deltas over pinned Deltafin commits.
- [`evaluation/`](evaluation/): P0/P1 qualification gates and resumable paired runners.
- [`reports/`](reports/): versioned technical reports and machine-readable results.
- [`environment-lock.json`](environment-lock.json): the CUDA, PyTorch, Python, toolchain, dependency and source-identity lock for the current GB10 reference environment.
- [`tools/verify_environment.py`](tools/verify_environment.py): an offline verifier that performs no writes.

Upstream commit, file counts, hashes and reconstruction metadata for the overlays are recorded in [overlays/manifest.json](overlays/manifest.json).

## License

**This repository is licensed under the Apache License 2.0.** All original code, documentation and contributions are released under [Apache-2.0](LICENSE).
