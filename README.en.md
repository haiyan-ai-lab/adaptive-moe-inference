<h1 align="center">Adaptive MoE Inference for Kimi K3</h1>

<p align="center"><strong>Expert streaming for models larger than memory, reversible runtime profiles, and reproducible evidence</strong></p>

<p align="center">
  <a href="README.md"><img alt="Simplified Chinese README" src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-README-57606a?style=flat"></a>
  <a href="README.en.md"><img alt="English (current)" src="https://img.shields.io/badge/English-Current-1f6feb?style=flat"></a>
</p>

<p align="center">
  <img alt="Kimi K3 checkpoint c5d1dd4" src="https://img.shields.io/badge/Kimi_K3-c5d1dd4-24292f?style=flat-square">
  <img alt="Current measured reference: one NVIDIA GB10" src="https://img.shields.io/badge/Current_Measured_Reference-1x_NVIDIA_GB10-76b900?style=flat-square">
  <img alt="CUDA 13.0" src="https://img.shields.io/badge/CUDA-13.0-76b900?style=flat-square">
  <img alt="PyTorch 2.11.0 plus cu130" src="https://img.shields.io/badge/PyTorch-2.11.0%2Bcu130-ee4c2c?style=flat-square">
  <a href="LICENSE"><img alt="Apache 2.0 License" src="https://img.shields.io/badge/License-Apache--2.0-57606a?style=flat-square"></a>
</p>

<p align="center"><strong>2.78T Parameters</strong> · 93 Layers · 896+2 Experts · Top-16 Routing</p>

---

This project targets large MoE models such as Kimi K3 whose weights are much larger than device memory, publishing route-driven expert streaming, reversible runtime profiles and reproducible evidence. Its first end-to-end measured platform is a single NVIDIA DGX Spark (GB10) with 128 GB of unified memory. On that platform, the **2.78T-parameter, 104.2B-activated-per-token** model executes the full 93-layer path while retaining all 896 routed experts, both shared experts and Top-16 routing.

The roughly 1.56 TB of weights is far larger than the measured device's memory, so inference here is not "fit the model in VRAM" but **route-driven expert streaming between unified memory and NVMe**. This repository publishes the implementation, validation status, measured comparisons and rollback boundaries.

## Technical highlights and distinctive mechanisms

### 1. Route-driven expert streaming beyond device memory

Fetch the experts selected for each token from NVMe and pipeline storage reads, memory transfer and computation.

- **Current status**: roughly 1.56 TB of weights run on a device with 128 GB of unified memory while the full 93-layer path retains 896+2 experts and Top-16 routing.

### 2. Structurally complete path and reversible efficiency profile

The Full93 path and Structural68 profile share one checkpoint, switch at runtime and never delete weights.

- **Current status**: both profiles are measured; Structural68 is explicitly approximate.

### 3. Shared-expert residency

Keep the shared experts used by every layer in memory to avoid repeated reads.

- **Current status**: [component-level Full93 measurements](overlays/deltafin-exact/tools/baselines/full93-shared-resident-ROUND_SUMMARY.md) pass short-output token-identical checks, with broader quality validation continuing.

### 4. Fixed-length four-request batching with row-wise exactness

Four requests share spine and expert reads while each row is checked against its single-request output.

- **Current status**: [three confirmation runs](overlays/deltafin-pruning/tools/baselines/structural68-b1-b4-frozen-ROUND_SUMMARY.md) pass 4/4 row token identity and resource gates; the current path targets fixed-length batch workloads.

## Technical baselines and measured improvements

1. **Reversible efficiency profile versus the structurally complete path**: on the same hardware, weights and protocol, Structural68 improves decode throughput by 37.2%, reduces time to first token by 27.8%, and reduces the process-read proxy per token by 31.2% relative to Full93.
2. **Shared-expert residency versus sequential loading**: with about 11.324 GiB of resident memory, decode throughput improves by 10.27%, the process-read proxy per token falls by 17.31%, and preload wait falls by 36.15%.
3. **Fixed-length four-request batching versus the single-request path**: relative to Structural68 single-request execution, aggregate throughput improves by 103.5% and the process-read proxy per token falls by 57.9%, while per-request throughput falls by about 49%.

> Validation scope: all results in this section come from same-environment tests on one NVIDIA GB10; additional platforms and broader scenarios will be validated through subsequent ports.

## Future work and expected headroom

Current scenario-level measurements show roughly 10% component-level headroom on the structurally complete path, about 1.57× directional potential from fixed-prefix state reuse, and about 2.03× aggregate throughput from fixed-length four-request batching. The next goal is to extend these point results into broader, reproducible end-to-end capabilities.

1. **Expert delivery and read reuse**: continue improving shared-expert residency, expert prefetch and storage-to-compute pipelining to reduce wait time on the structurally complete path.
2. **KDA state and long context**: extend the [fixed-prefix validation](overlays/deltafin-exact/tools/baselines/k3-official-report-optimization-map.md) to multiple prefixes, sparse checkpoints and service-level caching, while continuing to evaluate FlashKDA.
3. **Dynamic batching**: extend fixed-length four-request execution to variable-length requests, dynamic admission and independent termination, carrying its aggregate-throughput advantage into real serving workloads.
4. **Multi-token generation**: the repository already includes a [speculative decoding framework](overlays/deltafin-exact/tools/spec_decode.py) in which Kimi K3 verifies every accepted token; MTP/EAGLE-3 will enter end-to-end evaluation when compatible predictor weights are available.
5. **Quality and reproducibility**: extend long-context and multi-turn validation, publish a broader reproducible quality suite, and add repeated-run and variance reporting.
6. **Common promotion criteria**: a candidate should generally deliver at least 5% repeatable end-to-end improvement while passing output validation, no-swap, no-OOM, no-silent-fallback and rollback requirements.

## Platform expansion

1. **Current measured deployment**: this release completes deployment, tuning and end-to-end measurement on one NVIDIA DGX Spark (GB10); it is the first measured reference platform, not the project boundary.
2. **Platform expansion roadmap**: the project will progressively extend adaptation and validation to NVIDIA H200, H20, additional NVIDIA GPUs, and China-developed GPU/NPU platforms under a consistent methodology for environment, correctness, performance and resource evaluation.
3. **China-developed compute adaptation**: the project welcomes access to China-developed GPU/NPU environments, and hardware vendors, system-software teams and community contributors are welcome to submit an Issue or Pull Request (PR) for operator ports and optimization validation.

## Model checkpoint

- **Checkpoint**: Moonshot AI's official [`moonshotai/Kimi-K3`](https://huggingface.co/moonshotai/Kimi-K3/tree/c5d1dd4c428bd1ce8b88c5044f3b6ccde9e3b721)
- **Revision**: [`c5d1dd4c428bd1ce8b88c5044f3b6ccde9e3b721`](https://huggingface.co/moonshotai/Kimi-K3/commit/c5d1dd4c428bd1ce8b88c5044f3b6ccde9e3b721)
- **Weight format**: 96 Safetensors shards (about 1.56 TB); routed experts retain the official MXFP4 representation, while the resident spine is converted to packed INT8 for local execution.
- **Runtime profiles**: Full93 and Structural68 share this same locked checkpoint; the 68-layer option is a runtime profile, not a separate checkpoint or fine-tuned model.

> Within the current same-question canary, the full 93-layer path aligns with the official cloud service on the main answer conclusions, with no obvious systematic degradation observed.

## Locked runtime environment

Full93 and Structural68 use the same locked environment:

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

## Measured results

Summary of **36 single-stream runs** under protocol v2.

| Profile | Valid runs | Median TTFT | Median decode | Median process-read proxy/output token |
|---|---:|---:|---:|---:|
| Full 93 layers (896+2 experts, Top-16) | 12 | 212.7 s | 0.0699 token/s | 71.3 GiB |
| 68-layer structural pruning | 24 | 153.5 s | 0.0959 token/s | 49.0 GiB |

- All 36 runs **passed every resource gate**, with zero cgroup and process swap throughout and zero CUDA MoE synchronous fallbacks.
- Hard memory ceiling of 100 GiB (`MemoryMax=100G`, `MemorySwapMax=0`); no OOM event.
- The two profiles have median process-accounted storage-read proxies of 71.3 and 49.0 GiB per emitted token. Together with expert-fetch waits, this shows that expert-weight supply and the I/O path are among the system's strongest constraints, making read reduction and reuse the highest-value throughput levers.

The pruned profile is a runtime layer mask; weights are not deleted and the full path remains available. The mask proves itself arithmetically: active layer calls equal 68 × emitted tokens, closing exactly on all 24 runs.

### What each profile is for

The full profile validates the structurally complete route; the 68-layer profile is an explicit opt-in for efficient local operation and deployment exploration. Same weights, two run modes, switchable at any time.

68 is not an arbitrary layer count but the efficiency knee of the pruning curve: cutting to 84 layers delivers about +9.91%, and cutting to 68 reaches **+35.75% with the process-read proxy/token down 31.23%**. In the separate single-stream depth sweep, the three paired 68-versus-66 runs improved median decode throughput by 3.27%; a separate fixed four-way [B4 approximate discovery](overlays/deltafin-pruning/tools/baselines/max-throughput-66-b4-ROUND_SUMMARY.md#result) measured 2.34%. The protocols differ, and neither result passed the 5% promotion gate, leaving 68 layers as the most valuable current balance of performance, read volume and answer quality.

It leads the full profile on three core efficiency metrics: **+37.2%** decode throughput, **-27.8%** time to first token, and **-31.2%** process-read proxy per output token. Together, these gains materially improve data-supply efficiency and create clear headroom for lower I/O overhead and per-token operating cost.

A **paired** comparison over the 12 requests both profiles answered shows that the pruned profile has lower time to first token on 12 of 12 (median change **-29.95%**), higher decode throughput on 12 of 12 (**+37.33%**), and a lower process-read proxy per output token on 11 of 12 (**-30.81%**).

Memory headroom differs too: the full profile hit the 100 GiB ceiling on **all** 12 runs, while the pruned profile touched it on 18 of 24 and bottomed out at 87.4 GiB. That gap matters for anything long-running.

On the publicly frozen 68-layer fixed-length 4-way row-exact short-output batch path, aggregate throughput reaches **+103.5%** and the process-read proxy drops from 58.5 GB to 24.6 GB per token (**-57.9%**, with four requests sharing one weight read). In every repeat, 4/4 rows remain token-identical to their corresponding 68-layer single-stream oracles. Per-request throughput falls by about 49%, meaning per-token latency nearly doubles, so this path is best suited to batch workloads.

This path completed three valid confirmation runs with aggregate throughput spanning 0.192–0.214 token/s. The two rotated results were about 9–10% below the unrotated result, and that variance is retained in the public range. The full contract and repeat records are in the [frozen summary](overlays/deltafin-pruning/tools/baselines/structural68-b1-b4-frozen-ROUND_SUMMARY.md) and the [row-exact summary](overlays/deltafin-pruning/tools/baselines/b4-row-exact-batched-ROUND_SUMMARY.md).

## Quality

Current quality checks cover the first measured path on a single DGX Spark and use a short-question canary oriented toward everyday use.

The full 93-layer path was checked question by question in the current same-question canary. Its core answer conclusions broadly align with the official cloud service, demonstrating stable local inference quality within the present validation scope.

The 68-layer profile shows strong potential in the current short-question checks. Its main observed tendency is to produce fuller, longer answers: a median of 119 tokens on matched questions versus 53 for the full profile, with further response-convergence improvements on the roadmap.

The repository also publishes compact quality oracles, prompts and methodology for reviewing the current results.

## Model structure and optimization constraints

In Kimi K3's official configuration the MoE latent dimension `routed_expert_hidden_size` is `3584`, exactly half the hidden dimension of `7168`, while a single expert's intermediate dimension `moe_intermediate_size` is `3072`: the model projects down to half width before running a larger expert pool there, and `896-choose-16` still leaves sparsity at `1/56`. Doubling the expert count therefore does not imply free redundancy to cut — a constraint that bounds what pruning can be expected to deliver.

## Repository layout

- [`overlays/`](overlays/): Kimi K3 changes overlaid on a pinned Deltafin commit (474 payloads plus provenance).
- [`environment-lock.json`](environment-lock.json): the DGX Spark CUDA, PyTorch, Python, toolchain, dependency and source-identity lock.
- [`tools/verify_environment.py`](tools/verify_environment.py): an offline verifier that performs no writes.

Upstream commit, file counts, hashes and reconstruction metadata for the overlays are recorded in [overlays/manifest.json](overlays/manifest.json).

## License

**This repository is licensed under the Apache License 2.0.** All original code, documentation and contributions are released under [Apache-2.0](LICENSE).
