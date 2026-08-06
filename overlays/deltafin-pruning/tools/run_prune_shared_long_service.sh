#!/usr/bin/env bash
# Guarded four-request OpenAI service campaign for 68-layer shared residency.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
python_bin=python3
out=${1:?usage: $0 OUTPUT_DIR [MANIFEST_JSON] [baseline|lazy|preloaded]}
manifest_source=${2:-"$root/tools/prune_shared_service_manifest.json"}
mode=${3:-lazy}
guard="$root/tools/run_guarded_prune_shared_service.py"
verifier="$root/tools/verify_prune_shared_service.py"
mask68='0,1,2,3,4,5,6,7,8,9,10,11,12,17,18,19,20,21,22,23,24,33,34,35,36,44,45,46,47,48,53,54,55,56,57,58,59,60,62,63,64,65,66,67,68,69,70,71,72,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92'

if [[ -e "$out" ]]; then
  echo "output directory already exists: $out" >&2
  exit 2
fi
if [[ -z "${INVOCATION_ID:-}" ]]; then
  echo 'run inside one user-systemd transient' >&2
  exit 64
fi
case "$mode" in baseline|lazy|preloaded) ;; *) echo 'mode must be baseline, lazy, or preloaded' >&2; exit 2 ;; esac
for required in "$manifest_source" "$guard" "$verifier"; do
  [[ -f "$required" ]] || { echo "missing required input: $required" >&2; exit 2; }
done

clear_inherited_performance_environment() {
  local key
  while IFS= read -r key; do
    case "$key" in
      K3_*|PYTORCH_*|OMP_*|MKL_*|VECLIB_*|METAL_*|MLX_*) unset "$key" ;;
    esac
  done < <(compgen -e)
}
clear_inherited_performance_environment

service_env=(
  "K3_APPROX=0"
  "K3_COMPILE=0"
  "K3_CUDA_CACHE_TRIM=1"
  "K3_CUDA_DIRECT_PREAD=0"
  "K3_CUDA_EXPERT_CACHE=0"
  "K3_CUDA_EXPERT_CACHE_LAYERS=92"
  "K3_CUDA_EXPERT_CACHE_RESERVE=2GiB"
  "K3_CUDA_GROUP_SIZE=4"
  "K3_CUDA_INT8_DEQUANT=on"
  "K3_CUDA_INT8_GEMV_WARPS=1"
  "K3_CUDA_STAGE_SLOTS=1"
  "K3_CUDA_T1_FAST=1"
  "K3_CUDA_T1_RECORD_ONCE=0"
  "K3_CUDA_T1_SCRATCH=0"
  "K3_CUDA_UPLOAD_PROFILE=0"
  "K3_CUDA_UPLOAD_STREAM=0"
  "K3_DEV=cuda"
  "K3_DTYPE=fp32"
  "K3_EXPERT_PREFETCH=0"
  "K3_EXPERT_READ=pread"
  "K3_FAST_MOE=1"
  "K3_FETCH=v2"
  "K3_INT8_KDA_QKV=0"
  "K3_INT8_LM_HEAD=1"
  "K3_INT8_LM_HEAD_MAX_T=1"
  "K3_LAYER_IO_TELEMETRY=1"
  "K3_MLA_QUERY_ALIAS=0"
  "K3_MOE=cuda"
  "K3_MOE_TOP_K=16"
  "K3_NATIVE_INT8=on"
  "K3_PILOT=0"
  "K3_PREAD_DEPTH=2"
  "K3_PREAD_MAX_FREE=40"
  "K3_PREAD_NOCACHE=1"
  "K3_PREAD_RING=0"
  "K3_PREAD_WORKERS=8"
  "K3_PREFETCH=1"
  "K3_PRELOAD=1"
  "K3_PROFILE=0"
  "K3_PRUNE_ACTIVE_LAYERS=68"
  "K3_PRUNE_CALIBRATE=0"
  "K3_PRUNE_LAYER_MASK=$mask68"
  "K3_PRUNE_MODE=structural"
  "K3_PRUNE_MOE_BYPASS_LAYERS=0"
  "K3_PRUNE_SHARED_EXPERTS=2"
  "K3_REQUIRE_MIN_MEM_AVAILABLE_GIB=64"
  "K3_REQUIRE_GPU_DUTY=1"
  "K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH=1"
  "K3_REQUIRE_RUNTIME_IO=1"
  "K3_REQUIRE_SPINE_RESIDENT_BYTES=0"
  "K3_REQUIRE_SPINE_RESIDENT_LAYERS=0"
  "K3_RESPONSE_MEMO_ENTRIES=0"
  "K3_SERVER_GIGATOKEN=off"
  "K3_SERVER_MAX_TOKENS=10"
  "K3_SHORTCONV=auto"
  "K3_SHORTCONV_AUTO_MAX_T=1"
  "K3_SPEC=0"
  "K3_SPEC_AUDIT=1"
  "K3_SPINE=int8"
  "K3_SPINE_PRELOAD_DEPTH=2"
  "K3_SPINE_RESIDENT_GB=0"
  "K3_SPINE_STREAM_NOCACHE=1"
  "K3_TEMPLATES=1"
  "K3_TRACE=off"
  "K3_UAG_DRAFT=off"
)

if [[ "$mode" == baseline ]]; then
  service_env+=("K3_SHARED_RESIDENT_GB=0" "K3_REQUIRE_SHARED_RESIDENT_BYTES=0")
else
  service_env+=("K3_SHARED_RESIDENT_GB=9" "K3_REQUIRE_SHARED_RESIDENT_BYTES=8854685696")
fi
service_env+=("K3_SHARED_SERVICE_MODE=$mode")
readonly -a service_env

mkdir -p "$out"
cp -- "$manifest_source" "$out/manifest.json"
benchmark_status=0
env "${service_env[@]}" "$python_bin" "$guard" \
  --manifest "$out/manifest.json" --events-jsonl "$out/events.jsonl" \
  --host 127.0.0.1 --port 0 >"$out/stdout.log" 2>"$out/stderr.log" || benchmark_status=$?

verification_status=0
if (( benchmark_status == 0 )); then
  "$python_bin" "$verifier" "$out" \
    --output "$out/verification.json" --summary "$out/ROUND_SUMMARY.md" \
    >"$out/verify.stdout" 2>"$out/verify.stderr" || verification_status=$?
else
  printf 'verification skipped because guarded benchmark failed with status %s\n' \
    "$benchmark_status" >"$out/verify.stderr"
  : >"$out/verify.stdout"
fi
if (( benchmark_status != 0 )); then exit "$benchmark_status"; fi
exit "$verification_status"
