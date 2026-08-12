# K3 official report → Deltafin/GB10 optimization map

Source: *Kimi K3: Open Frontier Intelligence — Technical Report of Kimi K3*.
Pages 14, 17–18, and 22–25 were rendered from a local reference copy and visually checked.

## Official mechanisms and local status

| Report | Official mechanism | Current Deltafin state | Action |
|---|---|---|---|
| p14 | MXFP4 expert weights, MXFP8 activations, QAT; non-expert modules remain higher precision | Expert weights are MXFP4, but current exact contract uses FP32 activations/accumulation | Keep exact unchanged. MXFP8 activation is separate approximate/QAT-aligned branch. |
| p14 | One-layer MTP converted to EAGLE-3 draft using low/mid/high AttnRes features, unrolled seven steps | Local checkpoint reports `num_nextn_predict_layers=0`; no official draft weights found | Block full-model work until official draft exists. Do not repeat failed 68-layer self-draft. |
| p17–18 | CUTLASS chunkwise FlashKDA overlaps intra-chunk work and exact cross-chunk state propagation; SM-level context parallelism | `tools/fla/ops/kda/__init__.py` runs a Python/PyTorch token loop | Build exact KAT first at T=1/32/128/512. Full-model only if T>=128 speedup >=2x or estimated TTFT gain >=10%. |
| p22–24 | Unified MLA KV and fixed-size KDA-state prefix cache; 512-token chained hashes, sparse turn-boundary checkpoints, read-only snapshots/COW | Existing full-93 prefix-cache KAT validates one fixed prefix and already reports about 1.57x / TTFT -36% | Extend to multi-prefix lifecycle, sparse KDA checkpoints, COW, and service LRU. Report startup/build separately from ready/steady TTFT. |
| p24 | ReplaySSM reconstructs accepted KDA state from projected draft inputs | Current speculative path lacks official EAGLE draft | Reuse only after valid draft exists; exact final target remains authoritative. |
| p24 | Block AttnRes inter-block side stream and intra-block merge+RMSNorm fusion | Current modeling path executes sequential PyTorch operations | Real-shape microbenchmark; stop if cumulative end-to-end estimate <5%. |
| p24–25 | Latent down-projection + router fusion and overlapped shared expert execution | Shared-resident exists; independent shared/routed CUDA overlap is not yet the frozen path | Highest near-term exact PoC: full-93 shared prewarm + side stream + event join. |
| p25 | Token-centric WarpDecode, lane teams, offline-permuted expert layout | Current MXFP4 kernel is one block per output with shared reduction | Representative expert KAT at T=1/2/4. Require >=1.5x before any larger layout conversion. |

## Execution priority

1. Complete B4 oracle diagnosis and freeze exact B1/throughput contracts.
2. Full-93 shared-expert resident + independent CUDA stream overlap.  Prewarm
   all approximately 11.324 GiB before ready; require exact output plus TPS
   >=5% or preload-wait reduction >=20%.
3. FlashKDA exact KAT, then 34/128-token prefill only if micro gate passes.
4. WarpDecode representative-expert KAT; no 1.45 TB rewrite before gate.
5. Expand prefix cache to official KDA-aware multi-prefix design.
6. Latent-router and AttnRes fusion microbenchmarks.
7. Official EAGLE-3 remains blocked on weights. MXFP8 remains approximate.

All full-model work keeps user-systemd isolation, `MemorySwapMax=0`, no
concurrent Kimi/protected workload, CUDA active, zero fallback/OOM, and independent
token/text oracle checks.  Current user-approved diagnostic memory ceiling is
100 GiB via explicit `K3_MEMORY_MAX_GIB=100`; default remains 96 GiB.
