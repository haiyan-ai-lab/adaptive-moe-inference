# K3 official report to Deltafin/GB10 optimization map

Source: *Kimi K3: Open Frontier Intelligence — Technical Report of Kimi K3*.
Pages 14, 17–18, and 22–25 were rendered from a local reference copy and visually checked.

| Official mechanism | Local result | Status / next action |
|---|---|---|
| Shared expert overlap | Full93 resident-only gives +10.27% paired steady TPS, physical read/token -17.31%, preload wait -36.15%. Side-stream overlap is neutral/harmful. | **Promote resident-only exact.** Keep `K3_INT8_SHARED_OVERLAP=0`. |
| FlashKDA chunkwise Prefill | Official native sm_121a builds. T=32/128/512 micro speedup 41.85x/78.10x/101.45x, but output and final state differ from current FP32 recurrence. | **Reject exact v1 integration.** Keep as approximate/long-context candidate; exact-friendly FP32-state KAT only after Amdahl profiling. |
| WarpDecode token-centric MXFP4 | Exact row-warp PoC passed all W1/W2/W3 B1/B2/B4 bitwise gates, but warp8 geometric speedup is only 1.045x. | **Stop before layout conversion.** Keep default kernel; no 1.45 TB offline-permuted copy. |
| KDA-aware prefix cache | Existing single-prefix full93 KAT reports about 1.57x and TTFT about -36%. | Extend to chained hashes, sparse turn checkpoints, read-only snapshots/COW, multi-session LRU. |
| Latent router / AttnRes fusion | Not yet measured locally. | Real-shape microbench only after WarpDecode; stop if cumulative end-to-end estimate is below 5%. |
| EAGLE-3/MTP draft | Checkpoint has `num_nextn_predict_layers=0`; no official draft weights. | Blocked. Do not repeat 68-layer self-draft. |
| MXFP8 activations | Official QAT mechanism conflicts with current FP32 exact contract. | Approximate branch only. |

All full-model work remains user-systemd isolated with `MemoryMax=100G`,
`MemorySwapMax=0`, no concurrent Kimi/protected workload, CUDA active, fail-closed
telemetry, and independent output oracle checks.
