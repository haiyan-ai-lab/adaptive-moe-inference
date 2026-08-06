#!/usr/bin/env bash
# Predicted-best single-user chat64 service smoke. Must run in user systemd.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
out=${1:?usage: $0 OUTPUT_DIR [MANIFEST]}
manifest=${2:-"$root/tools/chat64_combined_service_manifest.json"}
python_bin=${DELTAFIN_PYTHON:-python3}
guard="$root/tools/run_guarded_chat64_combined_service.py"
verifier="$root/tools/verify_chat64_combined_service.py"
profiles="$root/tools/oracles/prune_arch_quality_manifest.json"
mask=$(jq -er '.profiles.chat64_v1.active_layers | map(tostring) | join(",")' "$profiles")
prefix=$(jq -cer '.prefix_token_ids' "$manifest")
max_new=$(jq -er '.max_new' "$manifest")

[[ -z "${INVOCATION_ID:-}" ]] && { echo 'run inside user-systemd transient' >&2; exit 64; }
[[ -e "$out" ]] && { echo "output exists: $out" >&2; exit 2; }
mkdir -p "$out"
cp -- "$manifest" "$out/manifest.json"

clear_inherited_performance_environment() {
  local key
  while IFS= read -r key; do
    case "$key" in K3_*|PYTORCH_*|OMP_*|MKL_*|VECLIB_*|METAL_*|MLX_*) unset "$key" ;; esac
  done < <(compgen -e)
}
clear_inherited_performance_environment

benchmark_status=0
env \
  K3_MEMORY_MAX_GIB=100 \
  K3_APPROX=0 K3_COMPILE=0 K3_DEV=cuda K3_DTYPE=fp32 \
  K3_SPINE=int8 K3_FAST_MOE=1 K3_FETCH=v2 K3_EXPERT_READ=pread \
  K3_MOE=cuda K3_MOE_TOP_K=16 K3_PRUNE_SHARED_EXPERTS=2 \
  K3_PRUNE_MODE=structural K3_PRUNE_ACTIVE_LAYERS=64 \
  K3_PRUNE_LAYER_MASK="$mask" K3_PRUNE_MOE_BYPASS_LAYERS=0 \
  K3_PREAD_NOCACHE=1 K3_PREAD_WORKERS=8 K3_PREAD_MAX_FREE=40 \
  K3_PREAD_DEPTH=2 K3_PREAD_RING=1 K3_PRELOAD=1 K3_PREFETCH=1 \
  K3_EXPERT_PREFETCH=0 K3_SPINE_PRELOAD_DEPTH=2 \
  K3_CUDA_PREFILL_GROUPED=1 K3_CUDA_PREFILL_GROUP_SIZE=4 \
  K3_CUDA_PREFILL_SLOTS=4 K3_CUDA_PREFILL_COMPLETION_ORDER=0 \
  K3_CUDA_STAGE_SLOTS=2 K3_CUDA_UPLOAD_STREAM=1 K3_CUDA_UPLOAD_PROFILE=1 \
  K3_CUDA_GROUP_SIZE=4 K3_CUDA_T1_FAST=1 K3_CUDA_DIRECT_PREAD=0 \
  K3_CUDA_EXPERT_CACHE=0 K3_CUDA_EXPERT_CACHE_LAYERS=92 \
  K3_CUDA_EXPERT_CACHE_RESERVE=2GiB K3_CUDA_CACHE_TRIM=1 \
  K3_CUDA_INT8_DEQUANT=on K3_CUDA_INT8_GEMV_WARPS=1 \
  K3_INT8_LM_HEAD=1 K3_INT8_LM_HEAD_MAX_T=1 K3_NATIVE_INT8=on \
  K3_INT8_KDA_QKV=0 K3_MLA_QUERY_ALIAS=0 K3_TEMPLATES=1 \
  K3_SHORTCONV=auto K3_SHORTCONV_AUTO_MAX_T=1 \
  K3_SPINE_STREAM_NOCACHE=1 K3_SPINE_RESIDENT_GB=0 \
  K3_SHARED_RESIDENT_GB=8 K3_REQUIRE_SHARED_RESIDENT_BYTES=8326047744 \
  K3_PREFIX_CACHE_TOKEN_IDS="$prefix" K3_RESPONSE_MEMO_ENTRIES=0 \
  K3_SERVER_GIGATOKEN=off K3_SERVER_MAX_TOKENS="$max_new" \
  K3_SPEC=1 K3_SPEC_DEPTH=1 K3_SPEC_ROLLBACK=replay K3_SPEC_AUDIT=1 \
  K3_SPEC_STRUCTURAL_EXPERIMENTAL=1 \
  K3_UAG_DRAFT=off K3_SELF_DRAFT_LAYERS='' \
  K3_LAYER_IO_TELEMETRY=1 K3_TRACE=off K3_PROFILE=0 \
  "$python_bin" "$guard" --manifest "$out/manifest.json" \
    --events-jsonl "$out/events.jsonl" --host 127.0.0.1 --port 0 \
    >"$out/stdout.log" 2>"$out/stderr.log" || benchmark_status=$?

verification_status=0
if [[ -f "$out/events.jsonl" && -f "$out/guard.json" ]]; then
  "$python_bin" "$verifier" "$out" --output "$out/summary.json" \
    --markdown "$out/ROUND_SUMMARY.md" || verification_status=$?
fi
if (( benchmark_status != 0 )); then exit "$benchmark_status"; fi
exit "$verification_status"
