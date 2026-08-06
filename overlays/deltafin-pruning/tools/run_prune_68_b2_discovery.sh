#!/usr/bin/env bash
# One fail-closed structural-68 + fixed-B2 discovery. Invoke via user systemd
# with MemoryMax=96G and MemorySwapMax=0.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
out=${1:-"$root/bench-results/prune-68-b2-discovery-$(date -u +%Y%m%dT%H%M%SZ)"}
venv=python3
oracle="$root/tools/oracles/prune68_b2_chat.json"
mask='0,1,2,3,4,5,6,7,8,9,10,11,12,17,18,19,20,21,22,23,24,33,34,35,36,44,45,46,47,48,53,54,55,56,57,58,59,60,62,63,64,65,66,67,68,69,70,71,72,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92'
prompt_a='In ten words: How does randomization reduce confounding in trials?'
prompt_b='用不超过20个中文字符回答：双因素认证为什么更安全？'

if [[ -z "${INVOCATION_ID:-}" ]]; then
  echo 'refusing direct full-model run; invoke from user systemd transient' >&2
  exit 64
fi
mkdir -p "$out"
printf '%s\n' "$prompt_a" "$prompt_b" >"$out/prompts.txt"
printf 'profile=structural68-b2\nactive_layers=68\nskipped_layers=25\ntop_k=16\nshared_experts=2\nbatch=2\nmax_new=8\nwarmup_decode=2\nchat_no_thinking=1\n' >"$out/contract.txt"
awk '/SwapFree:/ {print $2}' /proc/meminfo >"$out/swapfree-before-kb.txt"

cd "$root"
set +e
env \
  K3_FIXED_BATCH_APPROX_PROFILE=structural68 \
  K3_PRUNE_MODE=structural K3_PRUNE_ACTIVE_LAYERS=68 \
  K3_PRUNE_LAYER_MASK="$mask" K3_PRUNE_MOE_BYPASS_LAYERS=0 \
  K3_PRUNE_SHARED_EXPERTS=2 K3_PRUNE_CALIBRATE=0 \
  K3_DEV=cuda K3_SPINE=int8 K3_DTYPE=fp32 K3_APPROX=0 K3_MOE_TOP_K=16 \
  K3_REQUIRE_RUNTIME_IO=1 K3_REQUIRE_MIN_MEM_AVAILABLE_GIB=48 \
  K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH=1 K3_FAST_MOE=1 K3_FETCH=v2 \
  K3_EXPERT_READ=pread K3_PREAD_NOCACHE=0 K3_PREAD_WORKERS=8 \
  K3_PREAD_MAX_FREE=40 K3_PREAD_DEPTH=2 K3_PRELOAD=1 K3_PREFETCH=1 \
  K3_EXPERT_PREFETCH=0 K3_PILOT=0 K3_SPEC=0 K3_SPEC_AUDIT=1 \
  K3_UAG_DRAFT=off K3_TEMPLATES=1 K3_TRACE=off K3_PROFILE=0 \
  K3_INT8_KDA_QKV=0 K3_MLA_QUERY_ALIAS=0 K3_CUDA_INT8_DEQUANT=on \
  K3_MOE=cuda K3_CUDA_EXPERT_CACHE_LAYERS=92 \
  K3_CUDA_EXPERT_CACHE_RESERVE=2GiB K3_CUDA_EXPERT_CACHE=0 \
  K3_CUDA_CACHE_TRIM=1 K3_CUDA_T1_FAST=1 K3_CUDA_T1_RECORD_ONCE=0 \
  K3_CUDA_T1_SCRATCH=0 K3_CUDA_DIRECT_PREAD=0 K3_CUDA_UPLOAD_PROFILE=0 \
  K3_CUDA_GROUP_SIZE=4 K3_CUDA_PREFILL_GROUPED=1 \
  K3_CUDA_PREFILL_GROUP_SIZE=4 K3_CUDA_PREFILL_SLOTS=4 \
  K3_PREAD_RING=0 K3_COMPILE=0 K3_SHORTCONV=auto \
  K3_SHORTCONV_AUTO_MAX_T=1 K3_INT8_LM_HEAD=1 K3_NATIVE_INT8=on \
  K3_INT8_LM_HEAD_MAX_T=2 K3_CUDA_INT8_GEMV_WARPS=1 \
  K3_SPINE_STREAM_NOCACHE=1 K3_SPINE_RESIDENT_GB=0 \
  K3_REQUIRE_SPINE_RESIDENT_LAYERS=0 K3_REQUIRE_SPINE_RESIDENT_BYTES=0 \
  K3_SPINE_PRELOAD_DEPTH=2 K3_CUDA_STAGE_SLOTS=1 K3_CUDA_UPLOAD_STREAM=0 \
  "$venv" tools/run_guarded_fixed_batch.py \
    --prompt "$prompt_a" --prompt "$prompt_b" \
    --chat --chat-no-thinking --max-new 8 --warmup-decode 2 \
    --oracle-json "$oracle" --events-jsonl "$out/events.jsonl" \
    --result-json "$out/result.json" >"$out/stdout.log" 2>"$out/stderr.log"
status=$?
set -e

awk '/SwapFree:/ {print $2}' /proc/meminfo >"$out/swapfree-after-kb.txt"
if (( status == 0 )); then
  jq '{status, target_contract, batch_size, max_new, completion_token_ids,
      completion_text, aggregate_steady_tps, per_request_steady_tps,
      prefill_s:(.prefill_ns/1e9), wall_s:(.wall_ns/1e9),
      steady_physical_read_bytes:.steady_runtime_io.physical_read_bytes_approx,
      structural_end, cuda_end, cache_batch_evidence}' \
    "$out/result.json" >"$out/summary.json"
fi
printf 'structural68+B2 discovery: %s\n' "$out"
exit "$status"
