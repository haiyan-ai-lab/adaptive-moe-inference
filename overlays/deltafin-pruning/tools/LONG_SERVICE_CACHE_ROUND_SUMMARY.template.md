# ROUND_SUMMARY

Status: **VALID / INVALID**

## Results

| phase | n | steady TPS | server TTFT s | client TTFT s | server total s | read_bytes GB/token | rchar GB/token | cache hit | uploads | evictions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cold | 1 | | | | | | | | | |
| second | 1 | | | | | | | | | |
| steady | >=3 | | | | | | | | | |

`read_bytes` is the physical-read approximation. `rchar` is logical activity,
never a substitute for physical reads.
Repeated prompts combine Linux page-cache and CUDA expert-cache effects; CUDA
cache counters prove reuse, not isolated causality.

## Bottleneck and gain

- Second/cold TPS ratio:
- Steady/cold TPS ratio:
- Steady/cold read_bytes/token ratio:
- Offset bottleneck:
- Exact gate: 896 routed experts, 2 shared experts, Top-16, FP32, token/text
  oracle, CUDA active c368, no fallback/OOM/swap.

## Amdahl

- Expert-fetch fraction of cold request:
- Zero expert-fetch diagnostic upper bound:
- Scope/overlap caveat:

## AMPLIFICATION

For every high gain, state coverage, Amdahl ceiling, offset bottleneck, adjacent
requests/operators, cache-memory reinvestment, and 1-3 single-variable PoCs.

### PoC 1

- Change:
- Expected:
- Metrics:
- Stop:

## Evidence and rollback

- Manifest:
- Guard:
- Raw events:
- Verification:
- User-systemd launch command:
- Rollback command:
