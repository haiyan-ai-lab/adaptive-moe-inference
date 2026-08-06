#!/usr/bin/env bash
# Fail-closed structural-68 + fixed-B4 throughput discovery. Invoke only via
# user systemd with MemoryMax=100G and MemorySwapMax=0.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
out=${1:-"$root/bench-results/prune-68-b4-discovery-$(date -u +%Y%m%dT%H%M%SZ)"}
venv=${DELTAFIN_PYTHON:-python3}
oracle=${K3_B4_ORACLE_JSON:-"$root/tools/oracles/prune68_b4_chat.json"}
quality_prompt_file=${K3_B4_QUALITY_PROMPT_FILE:-}
lm_head_max_t=${K3_B4_LM_HEAD_MAX_T:-4}
oracle_mode=${K3_B4_ORACLE_MODE:-strict}
classification=${K3_B4_CLASSIFICATION:-approximate_bulk_throughput_discovery}
shared_resident_gib=${K3_SHARED_RESIDENT_GB:-0}
require_shared_resident_bytes=${K3_REQUIRE_SHARED_RESIDENT_BYTES:-0}
prewarm_shared=${K3_B4_PREWARM_SHARED:-0}
active_layers=${K3_B4_ACTIVE_LAYERS:-68}
diagnostic_mode=${K3_B4_DIAGNOSTIC_MODE:-mixed}
max_new=${K3_B4_MAX_NEW:-8}
row_exact_batched=${K3_B4_ROW_EXACT_BATCHED:-0}
memory_max_gib=${K3_MEMORY_MAX_GIB:-100}
max_system_swap_growth_mib=${K3_MAX_SYSTEM_SWAP_GROWTH_MIB:-512}
case "$active_layers" in
  68)
    mask='0,1,2,3,4,5,6,7,8,9,10,11,12,17,18,19,20,21,22,23,24,33,34,35,36,44,45,46,47,48,53,54,55,56,57,58,59,60,62,63,64,65,66,67,68,69,70,71,72,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92'
    ;;
  66)
    mask='0,1,2,3,4,5,6,7,8,9,10,11,12,17,18,19,20,21,22,23,24,34,35,36,44,45,46,47,48,54,55,56,57,58,59,60,62,63,64,65,66,67,68,69,70,71,72,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92'
    ;;
  *) echo 'K3_B4_ACTIVE_LAYERS must be 68 or 66' >&2; exit 2 ;;
esac
profile="structural${active_layers}"
p0='In ten words: How does randomization reduce confounding in trials?'
p1='用不超过20个中文字符回答：双因素认证为什么更安全？'
p2='In ten words: Why does regularization reduce overfitting in models?'
p3='用不超过20个中文字符回答：加密为什么能保护数据？'
case "$diagnostic_mode" in
  mixed) prompts=("$p0" "$p1" "$p2" "$p3") ;;
  duplicate-encryption) prompts=("$p3" "$p3" "$p3" "$p3") ;;
  rotate-0) prompts=("$p3" "$p0" "$p1" "$p2") ;;
  rotate-1) prompts=("$p0" "$p3" "$p1" "$p2") ;;
  rotate-2) prompts=("$p0" "$p1" "$p3" "$p2") ;;
  rotate-3) prompts=("$p0" "$p1" "$p2" "$p3") ;;
  single-encryption) prompts=("$p3") ;;
  quality-duplicate)
    if [[ -z "$quality_prompt_file" || ! -f "$quality_prompt_file" ]]; then
      echo 'quality-duplicate requires K3_B4_QUALITY_PROMPT_FILE' >&2
      exit 2
    fi
    quality_prompt=$(<"$quality_prompt_file")
    if [[ -z "$quality_prompt" || "$quality_prompt" == *$'\n'* ]]; then
      echo 'quality prompt file must contain exactly one non-empty line' >&2
      exit 2
    fi
    prompts=("$quality_prompt" "$quality_prompt" "$quality_prompt" "$quality_prompt")
    ;;
  *) echo 'unsupported K3_B4_DIAGNOSTIC_MODE' >&2; exit 2 ;;
esac

if [[ ! -f "$oracle" ]]; then
  echo "B4 oracle does not exist: $oracle" >&2
  exit 2
fi

case "$lm_head_max_t" in
  1|4) ;;
  *) echo 'K3_B4_LM_HEAD_MAX_T must be 1 or 4' >&2; exit 2 ;;
esac
case "$oracle_mode" in
  strict) oracle_args=() ;;
  audit) oracle_args=(--oracle-audit) ;;
  *) echo 'K3_B4_ORACLE_MODE must be strict or audit' >&2; exit 2 ;;
esac
if [[ "$active_layers" == 66 && "$oracle_mode" != audit ]]; then
  echo 'structural66 B4 requires K3_B4_ORACLE_MODE=audit' >&2
  exit 2
fi
case "$classification" in
  approximate_bulk_throughput_discovery|approximate_bulk_throughput_baseline) ;;
  *) echo 'unsupported K3_B4_CLASSIFICATION' >&2; exit 2 ;;
esac
if ! [[ "$shared_resident_gib" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
  echo 'K3_SHARED_RESIDENT_GB must be a non-negative number' >&2
  exit 2
fi
if ! [[ "$require_shared_resident_bytes" =~ ^[0-9]+$ ]]; then
  echo 'K3_REQUIRE_SHARED_RESIDENT_BYTES must be a non-negative integer' >&2
  exit 2
fi
case "$prewarm_shared" in
  0|1) ;;
  *) echo 'K3_B4_PREWARM_SHARED must be 0 or 1' >&2; exit 2 ;;
esac
if [[ "$diagnostic_mode" == quality-duplicate ]]; then
  if ! [[ "$max_new" =~ ^[0-9]+$ ]] || (( max_new < 1 || max_new > 50 )); then
    echo 'quality B4 K3_B4_MAX_NEW must be in [1,50]' >&2
    exit 2
  fi
  if (( max_new <= 2 )); then
    warmup_decode=0
  elif (( max_new == 3 )); then
    warmup_decode=1
  else
    warmup_decode=2
  fi
else
  case "$max_new" in
    2) warmup_decode=0 ;;
    8) warmup_decode=2 ;;
    *) echo 'K3_B4_MAX_NEW must be 2 or 8 outside quality mode' >&2; exit 2 ;;
  esac
fi
case "$row_exact_batched" in
  0|1) ;;
  *) echo 'K3_B4_ROW_EXACT_BATCHED must be 0 or 1' >&2; exit 2 ;;
esac
if [[ "$row_exact_batched" == 1 ]]; then
  if [[ "$active_layers" != 68 || "$oracle_mode" != strict ]]; then
    echo 'row-exact B4 requires structural68 with strict oracle mode' >&2
    exit 2
  fi
fi
case "$memory_max_gib" in
  96|100) ;;
  *) echo 'K3_MEMORY_MAX_GIB must be 96 or 100' >&2; exit 2 ;;
esac
if ! [[ "$max_system_swap_growth_mib" =~ ^[0-9]+$ ]]; then
  echo 'K3_MAX_SYSTEM_SWAP_GROWTH_MIB must be a non-negative integer' >&2
  exit 2
fi
if [[ "$diagnostic_mode" != mixed && "$classification" != approximate_bulk_throughput_discovery ]]; then
  echo 'B4 diagnostic modes require discovery classification' >&2
  exit 2
fi

if [[ -z "${INVOCATION_ID:-}" ]]; then
  echo 'refusing direct full-model run; invoke from user systemd transient' >&2
  exit 64
fi
mkdir -p "$out"
printf '%s\n' "${prompts[@]}" >"$out/prompts.txt"
batch_size=${#prompts[@]}
printf '%s\n' \
  "profile=${profile}-b4" \
  "classification=$classification" \
  "active_layers=$active_layers" "skipped_layers=$((93 - active_layers))" 'top_k=16' \
  'shared_experts=2' "batch=$batch_size" "max_new=$max_new" "warmup_decode=$warmup_decode" \
  "diagnostic_mode=$diagnostic_mode" \
  "row_exact_batched=$row_exact_batched" \
  "memory_max_gib=$memory_max_gib" \
  "max_system_swap_growth_mib=$max_system_swap_growth_mib" \
  'chat_no_thinking=1' "lm_head_max_t=$lm_head_max_t" \
  "oracle_mode=$oracle_mode" \
  "oracle=$oracle" \
  "shared_resident_gib=$shared_resident_gib" \
  "require_shared_resident_bytes=$require_shared_resident_bytes" \
  "prewarm_shared=$prewarm_shared" >"$out/contract.txt"
awk '/SwapFree:/ {print $2}' /proc/meminfo >"$out/swapfree-before-kb.txt"

cd "$root"
set +e
prompt_args=()
for prompt_value in "${prompts[@]}"; do
  prompt_args+=(--prompt "$prompt_value")
done
env \
  K3_MEMORY_MAX_GIB="$memory_max_gib" \
  K3_FIXED_BATCH_APPROX_PROFILE="$profile" \
  K3_FIXED_BATCH_SINGLE_DIAGNOSTIC="$(( batch_size == 1 ))" \
  K3_FIXED_BATCH_ROW_EXACT_BATCHED="$row_exact_batched" \
  K3_PRUNE_MODE=structural K3_PRUNE_ACTIVE_LAYERS="$active_layers" \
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
  K3_CUDA_T1_SCRATCH=0 K3_CUDA_DIRECT_PREAD=0 K3_CUDA_UPLOAD_PROFILE=1 \
  K3_CUDA_GROUP_SIZE=4 K3_CUDA_PREFILL_GROUPED=1 \
  K3_CUDA_PREFILL_GROUP_SIZE=4 K3_CUDA_PREFILL_SLOTS=4 \
  K3_CUDA_PREFILL_COMPLETION_ORDER=0 K3_PREAD_RING=1 K3_COMPILE=0 \
  K3_SHORTCONV=auto K3_SHORTCONV_AUTO_MAX_T=1 K3_INT8_LM_HEAD=1 \
  K3_NATIVE_INT8=on K3_INT8_LM_HEAD_MAX_T="$lm_head_max_t" K3_CUDA_INT8_GEMV_WARPS=1 \
  K3_SPINE_STREAM_NOCACHE=1 K3_SPINE_RESIDENT_GB=0 \
  K3_REQUIRE_SPINE_RESIDENT_LAYERS=0 K3_REQUIRE_SPINE_RESIDENT_BYTES=0 \
  K3_SPINE_PRELOAD_DEPTH=2 K3_CUDA_STAGE_SLOTS=2 K3_CUDA_UPLOAD_STREAM=1 \
  K3_CUDA_UMA_DIRECT_VIEW=0 \
  K3_SHARED_RESIDENT_GB="$shared_resident_gib" \
  K3_REQUIRE_SHARED_RESIDENT_BYTES="$require_shared_resident_bytes" \
  K3_B4_PREWARM_SHARED="$prewarm_shared" \
  "$venv" tools/run_guarded_fixed_batch.py \
    "${prompt_args[@]}" \
    --chat --chat-no-thinking --max-new "$max_new" --warmup-decode "$warmup_decode" \
    --oracle-json "$oracle" --events-jsonl "$out/events.jsonl" \
    --result-json "$out/result.json" "${oracle_args[@]}" \
    >"$out/stdout.log" 2>"$out/stderr.log"
status=$?
set -e

awk '/SwapFree:/ {print $2}' /proc/meminfo >"$out/swapfree-after-kb.txt"
if (( status == 0 )); then
  before=$(<"$out/swapfree-before-kb.txt")
  after=$(<"$out/swapfree-after-kb.txt")
  tolerance_kib=$((max_system_swap_growth_mib * 1024))
  decrease_kib=0
  if (( after < before )); then decrease_kib=$((before - after)); fi
  swap_ok=true
  swap_warning=false
  if (( decrease_kib > 0 )); then swap_warning=true; fi
  if (( decrease_kib > tolerance_kib )); then swap_ok=false; fi
  jq --argjson swap_before_kib "$before" --argjson swap_after_kib "$after" \
    --argjson swap_decrease_kib "$decrease_kib" \
    --argjson swap_tolerance_kib "$tolerance_kib" \
    --argjson swap_warning "$swap_warning" --argjson swap_ok "$swap_ok" \
    '{status, target_contract, batch_size, max_new, exact_output_match,
      oracle_audit, oracle_mismatches,
      completion_token_ids, completion_text, aggregate_steady_tps,
      per_request_steady_tps, prefill_s:(.prefill_ns/1e9),
      wall_s:(.wall_ns/1e9), startup_to_shared_ready_s,
      shared_resident_ready, shared_resident_end,
      steady_runtime_io, structural_end,
      cache_batch_evidence, row_exact_batched, row_exact_batch,
      cuda:{active:.cuda_end.active,
        calls:.cuda_end.calls, routes:.cuda_end.routes,
        prefill_grouped_calls:.cuda_end.prefill_grouped_calls,
        grouped_failclosed:.cuda_end.grouped_failclosed,
        sync_fallbacks:.cuda_end.sync_fallbacks},
      resource_gate:{global_swapfree_ok:$swap_ok,
        global_swapfree_warning:$swap_warning,
        swapfree_before_kib:$swap_before_kib,
        swapfree_after_kib:$swap_after_kib,
        swapfree_decrease_kib:$swap_decrease_kib,
        swapfree_tolerance_kib:$swap_tolerance_kib}}' \
    "$out/result.json" >"$out/summary.json"
  if [[ "$swap_ok" != true ]]; then
    echo "global SwapFree decline exceeds tolerance: before=$before after=$after tolerance=$tolerance_kib KiB" >&2
    status=75
  fi
fi
printf '%s+B%s discovery: %s\n' "$profile" "$batch_size" "$out"
exit "$status"
