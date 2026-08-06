<h1 align="center">Kimi K3 on DGX Spark</h1>

<p align="center"><strong>Full 93-layer Kimi K3 MoE inference on a single NVIDIA DGX Spark (GB10)</strong></p>

<p align="center">
  <a href="README.md"><img alt="Simplified Chinese README" src="https://img.shields.io/badge/%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-README-57606a?style=flat"></a>
  <a href="README.en.md"><img alt="English (current)" src="https://img.shields.io/badge/English-Current-1f6feb?style=flat"></a>
</p>

<p align="center">
  <img alt="Kimi K3 checkpoint c5d1dd4" src="https://img.shields.io/badge/Kimi_K3-c5d1dd4-24292f?style=flat-square">
  <img alt="NVIDIA DGX Spark GB10" src="https://img.shields.io/badge/DGX_Spark-GB10-76b900?style=flat-square">
  <img alt="CUDA 13.0" src="https://img.shields.io/badge/CUDA-13.0-76b900?style=flat-square">
  <img alt="PyTorch 2.11.0 plus cu130" src="https://img.shields.io/badge/PyTorch-2.11.0%2Bcu130-ee4c2c?style=flat-square">
  <a href="LICENSE"><img alt="Apache 2.0 License" src="https://img.shields.io/badge/License-Apache--2.0-57606a?style=flat-square"></a>
</p>

<p align="center"><strong>2.78T Parameters</strong> · 93 Layers · 896+2 Experts · Top-16 Routing</p>

---

Built around the trending Kimi K3, this project runs the **2.78T-parameter, 104.2B-activated-per-token** MoE model to completion on a single NVIDIA DGX Spark (GB10) with 128 GB of unified memory. All 93 layers execute; all 896 routed experts, both shared experts and Top-16 routing are kept intact.

The model is far larger than the machine's memory, so inference here is not "fit the model in VRAM" but **route-driven expert streaming between unified memory and NVMe**. This repository publishes the implementation and measured results.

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

This project focuses on complete Kimi K3 execution, system efficiency and engineering results on a single DGX Spark. Quality checks use a short-question canary oriented toward everyday use.

The full 93-layer path was checked question by question in the current same-question canary. Its core answer conclusions broadly align with the official cloud service, demonstrating stable local inference quality within the present validation scope.

The 68-layer profile shows strong potential in the current short-question checks. Its main observed tendency is to produce fuller, longer answers: a median of 119 tokens on matched questions versus 53 for the full profile, with further response-convergence improvements on the roadmap.

The repository also publishes compact quality oracles, prompts and methodology for reviewing the current results.

## Roadmap

- Extend validation to long-context and multi-turn workloads;
- Publish a broader reproducible quality suite;
- Add repeated-run and variance reporting.

## Technical highlights

1. **Complete exact path**: CUDA MXFP4 MoE, packed INT8 spine, I/O-H2D-compute pipelining, KDA/MLA optimization and prefix caching.
2. **Serving throughput**: B2/B4 continuous batching that balances aggregate throughput and per-request latency.
3. **Reversible efficiency profile**: runtime layer masks plus dynamic and layer-aware Top-K exploration, with weights intact and the full 93-layer path always recoverable.
4. **Native Kimi K3 mechanism research**: GB10 validation paths for FlashKDA, KDA-aware prefix cache, shared-expert residency/overlap and WarpDecode.

In Kimi K3's official configuration the MoE latent dimension `routed_expert_hidden_size` is `3584`, exactly half the hidden dimension of `7168`, while a single expert's intermediate dimension `moe_intermediate_size` is `3072`: the model projects down to half width before running a larger expert pool there, and `896-choose-16` still leaves sparsity at `1/56`. Doubling the expert count therefore does not imply free redundancy to cut — a constraint that bounds what pruning can be expected to deliver.

## Repository layout

- [`overlays/`](overlays/): Kimi K3 changes overlaid on a pinned Deltafin commit (474 payloads plus provenance).
- [`environment-lock.json`](environment-lock.json): the DGX Spark CUDA, PyTorch, Python, toolchain, dependency and source-identity lock.
- [`tools/verify_environment.py`](tools/verify_environment.py): an offline verifier that performs no writes.

Upstream commit, file counts, hashes and reconstruction metadata for the overlays are recorded in [overlays/manifest.json](overlays/manifest.json).

## License

**This repository is licensed under the Apache License 2.0.** All original code, documentation and contributions are released under [Apache-2.0](LICENSE).
