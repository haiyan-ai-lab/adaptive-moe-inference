#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${DELTAFIN_PYTHON:-python3}"
output_dir="${1:-}"
manifest_source="${2:-${root}/tools/long_service_cache_oracle.json}"
guarded_runner="${root}/tools/run_guarded_openai_service.py"
verifier="${root}/tools/verify_long_service_cache.py"

if [[ -z "${output_dir}" ]]; then
  echo "usage: $0 OUTPUT_DIR [MANIFEST_JSON]" >&2
  exit 2
fi
if [[ -e "${output_dir}" ]]; then
  echo "output directory already exists: ${output_dir}" >&2
  exit 2
fi
if [[ ! -x "${python_bin}" ]]; then
  echo "Deltafin Python is not executable: ${python_bin}" >&2
  exit 2
fi
for required in "${manifest_source}" "${guarded_runner}" "${verifier}"; do
  if [[ ! -f "${required}" ]]; then
    echo "required long-service cache input is missing: ${required}" >&2
    exit 2
  fi
done

# caller must launch this harness as a user systemd service with
# MemoryMax=96G and MemorySwapMax=0. Guard verifies cgroup, protected workload,
# concurrent Kimi/OpenAI service, same-user NVIDIA UVM clients, and >=64 GiB
# MemAvailable immediately before exec. Harness never manages user services.
clear_inherited_performance_environment() {
  local key
  while IFS= read -r key; do
    case "${key}" in
      K3_*|PYTORCH_*|OMP_*|MKL_*|VECLIB_*|METAL_*|MLX_*) unset "${key}" ;;
    esac
  done < <(compgen -e)
}
clear_inherited_performance_environment

readonly -a exact_env=(
  "K3_APPROX=0"
  "K3_COMPILE=0"
  "K3_CUDA_CACHE_TRIM=1"
  "K3_CUDA_DIRECT_PREAD=0"
  "K3_CUDA_EXPERT_CACHE=0"
  "K3_CUDA_EXPERT_CACHE_LAYERS=92"
  "K3_CUDA_EXPERT_CACHE_RESERVE=2GiB"
  "K3_CUDA_GROUP_SIZE=0"
  "K3_CUDA_INT8_DEQUANT=on"
  "K3_CUDA_INT8_GEMV_WARPS=1"
  "K3_CUDA_STAGE_SLOTS=1"
  "K3_CUDA_T1_FAST=1"
  "K3_CUDA_T1_RECORD_ONCE=0"
  "K3_CUDA_T1_SCRATCH=0"
  "K3_CUDA_UPLOAD_PROFILE=0"
  "K3_CUDA_UPLOAD_STREAM=0"
  "K3_DEV=cuda"
  "K3_DISABLE_GC=1"
  "K3_DTYPE=fp32"
  "K3_EXPERT_PREFETCH=0"
  "K3_EXPERT_READ=pread"
  "K3_FAST_MOE=1"
  "K3_FETCH=v2"
  "K3_INT8_KDA_QKV=0"
  # Long-service evidence must use dense head until packed head passes the
  # multi-prompt token-ID/text oracle, not merely one French prompt.
  "K3_INT8_LM_HEAD=0"
  "K3_INT8_LM_HEAD_MAX_T=1"
  "K3_MLA_QUERY_ALIAS=0"
  "K3_MOE=cuda"
  "K3_MOE_TOP_K=16"
  "K3_NATIVE_INT8=on"
  "K3_PILOT=0"
  "K3_PREAD_DEPTH=2"
  "K3_PREAD_MAX_FREE=40"
  "K3_PREAD_NOCACHE=0"
  "K3_PREAD_RING=0"
  "K3_PREAD_WORKERS=8"
  "K3_PREFETCH=1"
  "K3_PRELOAD=1"
  "K3_PROFILE=0"
  "K3_REQUIRE_EXACT_FULL_MOE=1"
  "K3_REQUIRE_MIN_MEM_AVAILABLE_GIB=64"
  "K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH=1"
  "K3_REQUIRE_RUNTIME_IO=1"
  "K3_REQUIRE_SPEC_ACCEPTED=1"
  "K3_REQUIRE_SPEC_DRAFTED=1"
  "K3_REQUIRE_SPEC_FULL_ACCEPTS=1"
  "K3_REQUIRE_SPEC_PASSES=1"
  "K3_REQUIRE_SPINE_RESIDENT_BYTES=0"
  "K3_REQUIRE_SPINE_RESIDENT_LAYERS=0"
  "K3_RESPONSE_MEMO_ENTRIES=0"
  "K3_SERVER_GIGATOKEN=off"
  "K3_SERVER_MAX_TOKENS=17"
  "K3_SHORTCONV=auto"
  "K3_SHORTCONV_AUTO_MAX_T=1"
  "K3_SPEC=1"
  "K3_SPEC_AUDIT=1"
  "K3_SPEC_DEPTH=1"
  "K3_SPEC_ROLLBACK=replay"
  "K3_SPINE=int8"
  "K3_SPINE_PRELOAD_DEPTH=2"
  "K3_SPINE_RESIDENT_GB=0"
  "K3_SPINE_STREAM_NOCACHE=1"
  "K3_TEMPLATES=1"
  "K3_TRACE=off"
  "K3_UAG_DRAFT=off"
)

echo "caller contract: user systemd MemoryMax=96G and MemorySwapMax=0" >&2
echo "I/O semantics: read_bytes is a physical-read approximation; rchar is logical read activity" >&2

# Check before creating evidence. Same guard repeats while holding the shared
# model lock across exec, closing the check/start race.
"${python_bin}" "${guarded_runner}" --check-only

mkdir -p -- "${output_dir}"
cp -- "${manifest_source}" "${output_dir}/manifest.json"

benchmark_status=0
env "${exact_env[@]}" \
  "${python_bin}" "${guarded_runner}" \
  --manifest "${output_dir}/manifest.json" \
  --events-jsonl "${output_dir}/events.jsonl" \
  --host 127.0.0.1 \
  --port 0 \
  --gigatoken off || benchmark_status=$?

verification_status=0
"${python_bin}" "${verifier}" "${output_dir}" \
  --output "${output_dir}/long-service-cache-verification.json" \
  --summary "${output_dir}/ROUND_SUMMARY.md" || verification_status=$?

if (( benchmark_status != 0 )); then
  exit "${benchmark_status}"
fi
exit "${verification_status}"
