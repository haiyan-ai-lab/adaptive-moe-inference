#!/usr/bin/env bash
# Frozen highest-aggregate-throughput profile. Run only inside user systemd
# with MemoryMax=96G and MemorySwapMax=0. This exact B4 bulk profile does not
# replace the single-request latency baseline.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
out=${1:-"$root/bench-results/max-throughput-b4-exact-$(date -u +%Y%m%dT%H%M%SZ)"}
venv=${DELTAFIN_PYTHON:-python3}
oracle="$root/tools/oracles/max-throughput-b4-exact.json"
prompts=(
  'The capital of France is'
  'The capital of Japan is'
  'The capital of China is'
  'The capital of Italy is'
)

if [[ -z "${INVOCATION_ID:-}" ]]; then
  echo 'refusing direct full-model run; use user systemd MemoryMax=96G MemorySwapMax=0' >&2
  exit 64
fi

mkdir -p "$out"
printf '%s\n' "${prompts[@]}" >"$out/prompts.txt"
printf '%s\n' \
  'profile=max-throughput-b4-exact' \
  'classification=exact_bulk_throughput' \
  'batch_size=4' \
  'max_new=8' \
  'warmup_decode=2' \
  'single_request_latency_regression=46-48%' \
  >"$out/contract.txt"
awk '/SwapFree:/ {print $2}' /proc/meminfo >"$out/swapfree-before-kb.txt"

cd "$root"
set +e
env \
  K3_DEV=cuda K3_SPINE=int8 K3_DTYPE=fp32 K3_APPROX=0 \
  K3_MOE_TOP_K=16 K3_REQUIRE_EXACT_FULL_MOE=1 K3_REQUIRE_RUNTIME_IO=1 \
  K3_REQUIRE_MIN_MEM_AVAILABLE_GIB=48 K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH=1 \
  K3_FAST_MOE=1 K3_FETCH=v2 K3_EXPERT_READ=pread K3_PREAD_NOCACHE=0 \
  K3_PREAD_WORKERS=8 K3_PREAD_MAX_FREE=40 K3_PREAD_DEPTH=2 \
  K3_PRELOAD=1 K3_PREFETCH=1 K3_EXPERT_PREFETCH=0 K3_PILOT=0 \
  K3_SPEC=0 K3_SPEC_AUDIT=1 K3_UAG_DRAFT=off K3_TEMPLATES=1 \
  K3_TRACE=off K3_PROFILE=0 K3_INT8_KDA_QKV=0 K3_MLA_QUERY_ALIAS=0 \
  K3_MOE=cuda K3_CUDA_INT8_DEQUANT=on K3_INT8_LM_HEAD=1 \
  K3_NATIVE_INT8=on K3_INT8_LM_HEAD_MAX_T=4 \
  K3_CUDA_INT8_GEMV_WARPS=1 K3_CUDA_T1_FAST=1 \
  K3_CUDA_T1_RECORD_ONCE=0 K3_CUDA_T1_SCRATCH=0 \
  K3_CUDA_GROUP_SIZE=4 K3_CUDA_PREFILL_GROUPED=1 \
  K3_CUDA_PREFILL_GROUP_SIZE=4 K3_CUDA_PREFILL_SLOTS=4 \
  K3_CUDA_PREFILL_COMPLETION_ORDER=0 K3_SPINE_PRELOAD_DEPTH=2 \
  K3_PREAD_RING=1 K3_CUDA_STAGE_SLOTS=2 K3_CUDA_UPLOAD_STREAM=1 \
  K3_CUDA_UPLOAD_PROFILE=1 K3_CUDA_UMA_DIRECT_VIEW=0 \
  K3_CUDA_EXPERT_CACHE_LAYERS=92 K3_CUDA_EXPERT_CACHE_RESERVE=2GiB \
  K3_CUDA_EXPERT_CACHE=0 K3_CUDA_CACHE_TRIM=1 \
  K3_CUDA_DIRECT_PREAD=0 K3_COMPILE=0 K3_SHORTCONV=auto \
  K3_SHORTCONV_AUTO_MAX_T=1 K3_SPINE_STREAM_NOCACHE=1 \
  K3_SPINE_RESIDENT_GB=0 K3_REQUIRE_SPINE_RESIDENT_LAYERS=0 \
  K3_REQUIRE_SPINE_RESIDENT_BYTES=0 \
  "$venv" tools/run_guarded_fixed_batch.py \
    --prompt "${prompts[0]}" --prompt "${prompts[1]}" \
    --prompt "${prompts[2]}" --prompt "${prompts[3]}" \
    --max-new 8 --warmup-decode 2 --oracle-json "$oracle" \
    --events-jsonl "$out/events.jsonl" --result-json "$out/result.json" \
    >"$out/stdout.log" 2>"$out/stderr.log"
status=$?
set -e

awk '/SwapFree:/ {print $2}' /proc/meminfo >"$out/swapfree-after-kb.txt"
if (( status == 0 )); then
  before=$(<"$out/swapfree-before-kb.txt")
  after=$(<"$out/swapfree-after-kb.txt")
  if (( after < before )); then
    echo "global SwapFree declined: before=$before after=$after KiB" >&2
    exit 75
  fi
  jq '{status, batch_size, max_new, exact_output_match,
      completion_token_ids, completion_text, aggregate_steady_tps,
      per_request_steady_tps, prefill_s:(.prefill_ns/1e9),
      wall_s:(.wall_ns/1e9), steady_runtime_io, cache_batch_evidence,
      cuda:{active:.cuda_end.active, calls:.cuda_end.calls,
        routes:.cuda_end.routes, grouped_failclosed:.cuda_end.grouped_failclosed,
        sync_fallbacks:.cuda_end.sync_fallbacks}}' \
    "$out/result.json" >"$out/summary.json"
fi
printf 'max-throughput B4 exact baseline: %s\n' "$out"
exit "$status"
