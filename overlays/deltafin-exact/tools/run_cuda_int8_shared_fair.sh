#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${DELTAFIN_PYTHON:-python3}"
output_dir="${1:?usage: $0 OUTPUT_DIR}"

[[ -x "${python_bin}" ]] || { echo "Deltafin Python unavailable" >&2; exit 2; }
[[ ! -e "${output_dir}" ]] || { echo "refusing existing output directory" >&2; exit 2; }
systemctl --user is-active --quiet deltafin-verify-tune.service && {
  echo "refusing deltafin-verify-tune overlap" >&2; exit 3; }
pgrep -af '[k]imi_run.py' >/dev/null && { echo "refusing Kimi overlap" >&2; exit 3; }
pgrep -af "${DELTAFIN_PROTECTED_PROCESS_PATTERN:-a^}" >/dev/null && {
  echo "protected MusicGen active" >&2; exit 4; }

available_kib="$(awk '/^MemAvailable:/ {print $2; exit}' /proc/meminfo)"
(( available_kib >= 64 * 1024 * 1024 )) || {
  echo "MemAvailable below 64 GiB" >&2; exit 5; }
cgroup_rel="$(awk -F: '$1 == "0" {print $3; exit}' /proc/self/cgroup)"
memory_max="/sys/fs/cgroup${cgroup_rel}/memory.max"
swap_max="/sys/fs/cgroup${cgroup_rel}/memory.swap.max"
[[ "$(<"${memory_max}")" == "$((96 * 1024 * 1024 * 1024))" ]] || {
  echo "requires MemoryMax=96G" >&2; exit 6; }
[[ "$(<"${swap_max}")" == 0 ]] || { echo "requires MemorySwapMax=0" >&2; exit 6; }
disk_probe="$(dirname "${output_dir}")"
while [[ ! -d "${disk_probe}" ]]; do disk_probe="$(dirname "${disk_probe}")"; done
disk_available_kib="$(df -Pk "${disk_probe}" | awk 'NR==2 {print $4}')"
(( disk_available_kib >= 20 * 1024 * 1024 )) || {
  echo "disk free below 20 GiB" >&2; exit 7; }

readonly expect_token_ids='[17374,13,646,606,142957,37092,387,7081,306,17374,13,646,14715,91527,16575,387,1280]'
readonly expect_text=' Paris. The Eiffel Tower is located in Paris. The Louvre Museum is also'

unset K3_SPINE_CACHE_GB K3_SPINE_CACHE_AUTO K3_SPINE_CACHE_FLOOR_GB
unset K3_SPINE_CACHE_TOL_GB K3_SPINE_CACHE_SHRINK
unset K3_SPEC_ORACLE_MANIFEST K3_SPEC_ORACLE_CASE K3_SPEC_FUZZ K3_SPEC_ADAPT

# Only K3_INT8_SHARED_EXPERTS differs. Candidate keeps all 896 routed experts,
# two shared experts, Top-16, MXFP4 routed weights and FP32 activation/accum.
common="K3_DEV=cuda K3_SPINE=int8 K3_DTYPE=fp32 K3_APPROX=0 K3_MOE_TOP_K=16 K3_REQUIRE_EXACT_FULL_MOE=1 K3_REQUIRE_RUNTIME_IO=1 K3_REQUIRE_MIN_MEM_AVAILABLE_GIB=16 K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH=1 K3_FAST_MOE=1 K3_FETCH=v2 K3_EXPERT_READ=pread K3_PREAD_NOCACHE=0 K3_PRELOAD=1 K3_PREFETCH=1 K3_EXPERT_PREFETCH=0 K3_PILOT=0 K3_SPEC=1 K3_SPEC_DEPTH=1 K3_SPEC_ROLLBACK=replay K3_SPEC_AUDIT=1 K3_REQUIRE_SPEC_PASSES=1 K3_REQUIRE_SPEC_DRAFTED=1 K3_REQUIRE_SPEC_ACCEPTED=1 K3_REQUIRE_SPEC_FULL_ACCEPTS=1 K3_UAG_DRAFT=off K3_TEMPLATES=1 K3_TRACE=off K3_PROFILE=0 K3_INT8_KDA_QKV=0 K3_MLA_QUERY_ALIAS=0 K3_CUDA_INT8_DEQUANT=on K3_MOE=cuda K3_CUDA_EXPERT_CACHE_LAYERS=92 K3_CUDA_EXPERT_CACHE_RESERVE=2GiB K3_CUDA_EXPERT_CACHE=368 K3_CUDA_CACHE_TRIM=1 K3_CUDA_T1_FAST=1 K3_CUDA_T1_RECORD_ONCE=0 K3_CUDA_T1_SCRATCH=0 K3_CUDA_DIRECT_PREAD=0 K3_CUDA_UPLOAD_PROFILE=0 K3_CUDA_STAGE_SLOTS=1 K3_CUDA_UPLOAD_STREAM=0 K3_CUDA_GROUP_SIZE=0 K3_COMPILE=0 K3_SHORTCONV=auto K3_SHORTCONV_AUTO_MAX_T=1 K3_INT8_LM_HEAD=1 K3_NATIVE_INT8=on K3_INT8_LM_HEAD_MAX_T=1 K3_CUDA_INT8_GEMV_WARPS=1 K3_INT8_SHARED_MAX_T=64 K3_INT8_SHARED_STAGE_SYNC=event K3_SPINE_STREAM_NOCACHE=1 K3_SPINE_RESIDENT_GB=0 K3_REQUIRE_SPINE_RESIDENT_LAYERS=0 K3_REQUIRE_SPINE_RESIDENT_BYTES=0 K3_SPINE_PRELOAD_DEPTH=2"
configs=(
  "${common} K3_INT8_SHARED_EXPERTS=0"
  "${common} K3_INT8_SHARED_EXPERTS=1"
)

echo "I/O rule: read_bytes approximate physical reads; rchar is logical only" >&2
exec "${python_bin}" "${root}/tools/bench.py" \
  --python "${python_bin}" --runner "${root}/tools/run_guarded_model.py" \
  --configs "${configs[@]}" --names packed-t2-shared-off packed-t2-shared-on \
  --order rotate --reps 3 --tokens 17 --warmup-steps 2 --timeout 1800 \
  --expect-token-ids "${expect_token_ids}" --expect-text "${expect_text}" \
  --output-dir "${output_dir}"
