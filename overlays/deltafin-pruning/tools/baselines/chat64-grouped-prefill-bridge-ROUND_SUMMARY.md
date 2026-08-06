# ROUND_SUMMARY — chat64 grouped-prefill exact bridge

Status: **single discovery passed; promoted as quality-test performance base**.

## Contract

- Profile: `chat64_v1`, 64 active blocks, Top-16, 2 shared experts.
- Prompt and chat/no-thinking template match the completed slow Python case.
- Oracle: 31 content token IDs and full text from
  `bench-results/chat64-quality-code-python-20260805-r1`.
- Only performance path changed: grouped prefill g4/s4, ordered completion,
  pread ring, two CUDA stage slots, upload stream/profile enabled.
- Decode remains T1; packed INT8 LM head and CUDA INT8 dequant remain enabled.

Evidence:

- slow control: `bench-results/chat64-quality-code-python-20260805-r1`;
- grouped candidate:
  `bench-results/chat64-grouped-bridge-code-python-20260805-r1`.

## Outcome

| metric | slow full-union | grouped g4/s4 | change |
|---|---:|---:|---:|
| TTFT/prefill | 124.8528 s | 56.8433 s | -54.47% |
| decode TPS | 0.102117 | 0.103499 | +1.35% |
| inference total | 428.4663 s | 356.4192 s | -16.82% |
| 32-token E2E TPS | 0.074685 | 0.089782 | +20.21% |
| total physical-read approximation | 1,681,819,590,656 B | 1,680,459,661,312 B | -0.08% |
| cgroup peak | 78,661,562,368 B | 81,031,380,992 B | +2.21 GiB |
| process/cgroup swap | 0 / 0 | 0 / 0 | pass |

Exactness and mechanism:

- `output_match=true`; all 31 content token IDs and text are identical.
- 63/63 active MoE layers used grouped prefill.
- 63 grouped calls, 3,585 groups, 2,583 token-layer inputs.
- requested raw-window slots 4; expert-slot high-water 16 = 4 windows x 4
  experts/group.
- completion order remained disabled; no window failure, grouped fallback,
  fail-close or CUDA sync fallback.
- upload stream active; CUDA active; no OOM or capacity clamp.

Physical reads are unchanged, so this result isolates overlap and removal of
the full-union barrier rather than less work. It satisfies the >=20% TTFT
promotion gate with ample margin.

## AMPLIFICATION

- Coverage: all 63 active MoE prefill layers and all 41 input tokens.
- Amdahl effect: prefill fell 68.01 seconds; decode was unchanged, limiting
  full-request gain to 16.82% for this 31-content-token answer.
- Remaining limiter: T1 decode storage supply, about 45.14 GB physical-read
  approximation per steady token and 0.1035 TPS.
- Reinvestment: all subsequent structure/quality tests use g4/s4. This avoids
  paying the rejected slow path twice.
- Next single-variable PoCs after structure winner: shared-expert prewarm,
  then exact T2. Each must add >=5% decode or E2E gain with identical tokens.
- Structure candidates stay approximate and separate; grouped-prefill numeric
  path remains exact relative to each candidate's own T1 oracle.

Rollback: unset `K3_CUDA_PREFILL_GROUPED`, `K3_CUDA_PREFILL_GROUP_SIZE`,
`K3_CUDA_PREFILL_SLOTS`, `K3_PREAD_RING`, `K3_CUDA_STAGE_SLOTS`,
`K3_CUDA_UPLOAD_STREAM`, and `K3_CUDA_UPLOAD_PROFILE` to restore slow
full-union prefill.
