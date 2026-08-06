#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${DELTAFIN_PYTHON:-python3}"
output_dir="${1:-}"

if [[ -z "${output_dir}" ]]; then
  echo "usage: $0 OUTPUT_DIR" >&2
  exit 2
fi
if [[ ! -x "${python_bin}" ]]; then
  echo "Deltafin Python is not executable: ${python_bin}" >&2
  exit 2
fi
if [[ -e "${output_dir}" ]]; then
  echo "output directory already exists: ${output_dir}" >&2
  exit 2
fi
if systemctl --user is-active --quiet deltafin-verify-tune.service; then
  echo "refusing to overlap deltafin-verify-tune.service" >&2
  exit 3
fi
if pgrep -af '[k]imi_run.py' >/dev/null; then
  echo "refusing to overlap another kimi_run.py" >&2
  exit 3
fi
if pgrep -af "${DELTAFIN_PROTECTED_PROCESS_PATTERN:-a^}" >/dev/null; then
  echo "refusing to overlap protected audio generation" >&2
  exit 4
fi

available_kib="$(awk '/^MemAvailable:/ {print $2; exit}' /proc/meminfo)"
minimum_kib=$((64 * 1024 * 1024))
if [[ ! "${available_kib}" =~ ^[0-9]+$ ]] || (( available_kib < minimum_kib )); then
  echo "MemAvailable below 64 GiB: ${available_kib:-unavailable} KiB" >&2
  exit 5
fi

# Caller service must set MemoryMax=96G and MemorySwapMax=0. This runner never
# creates or starts that service; it only verifies the active cgroup contract.
cgroup_rel="$(awk -F: '$1 == "0" {print $3; exit}' /proc/self/cgroup)"
memory_max_path="/sys/fs/cgroup${cgroup_rel}/memory.max"
swap_max_path="/sys/fs/cgroup${cgroup_rel}/memory.swap.max"
if [[ -z "${cgroup_rel}" || ! -r "${memory_max_path}" || ! -r "${swap_max_path}" ]]; then
  echo "cannot verify cgroup v2 memory.max and memory.swap.max" >&2
  exit 6
fi
expected_memory_max=$((96 * 1024 * 1024 * 1024))
if [[ "$(<"${memory_max_path}")" != "${expected_memory_max}" ]]; then
  echo "refusing without cgroup MemoryMax=96G: ${memory_max_path}" >&2
  exit 6
fi
if [[ "$(<"${swap_max_path}")" != "0" ]]; then
  echo "refusing without cgroup memory.swap.max=0: ${swap_max_path}" >&2
  exit 6
fi

disk_probe="$(dirname -- "${output_dir}")"
while [[ ! -d "${disk_probe}" ]]; do
  next_probe="$(dirname -- "${disk_probe}")"
  if [[ "${next_probe}" == "${disk_probe}" ]]; then
    echo "cannot resolve output filesystem for ${output_dir}" >&2
    exit 7
  fi
  disk_probe="${next_probe}"
done
disk_available_kib="$(df -Pk "${disk_probe}" | awk 'NR > 1 {v=$4} END {print v}')"
if [[ ! "${disk_available_kib}" =~ ^[0-9]+$ ]] || \
   (( disk_available_kib < 20 * 1024 * 1024 )); then
  echo "output filesystem has less than 20 GiB free" >&2
  exit 7
fi

# Immutable oracle from accepted packed-head exact n-gram T2 baseline.
readonly expect_token_ids='[17374,13,646,606,142957,37092,387,7081,306,17374,13,646,14715,91527,16575,387,1280]'
readonly expect_text=' Paris. The Eiffel Tower is located in Paris. The Louvre Museum is also'

unset K3_SPINE_CACHE_GB K3_SPINE_CACHE_AUTO K3_SPINE_CACHE_FLOOR_GB
unset K3_SPINE_CACHE_TOL_GB K3_SPINE_CACHE_SHRINK
unset K3_SPEC_ORACLE_MANIFEST K3_SPEC_ORACLE_CASE K3_SPEC_FUZZ K3_SPEC_ADAPT
unset K3_SPEC_MIN_N K3_SPEC_MAX_N K3_SPEC_RECUR_MATCH
unset K3_SPINE_PRELOAD_DEPTH

# Accepted exact CUDA baseline: packed INT8 LM head, CUDA spine dequant,
# stream-nocache, cache368, all routed/shared experts, Top-16, n-gram T2.
# Only K3_SPINE_PRELOAD_DEPTH changes. Its explicit presence in every config
# activates bench.py's fail-closed runner-config and runtime telemetry contract.
common="K3_DEV=cuda K3_SPINE=int8 K3_DTYPE=fp32 K3_APPROX=0 K3_MOE_TOP_K=16 K3_REQUIRE_EXACT_FULL_MOE=1 K3_REQUIRE_RUNTIME_IO=1 K3_REQUIRE_MIN_MEM_AVAILABLE_GIB=16 K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH=1 K3_FAST_MOE=1 K3_FETCH=v2 K3_EXPERT_READ=pread K3_PREAD_NOCACHE=0 K3_PRELOAD=1 K3_PREFETCH=1 K3_EXPERT_PREFETCH=0 K3_PILOT=0 K3_SPEC=1 K3_SPEC_DEPTH=1 K3_SPEC_ROLLBACK=replay K3_SPEC_AUDIT=1 K3_REQUIRE_SPEC_PASSES=1 K3_REQUIRE_SPEC_DRAFTED=1 K3_REQUIRE_SPEC_ACCEPTED=1 K3_REQUIRE_SPEC_FULL_ACCEPTS=1 K3_UAG_DRAFT=off K3_TEMPLATES=1 K3_TRACE=off K3_PROFILE=0 K3_INT8_KDA_QKV=0 K3_MLA_QUERY_ALIAS=0 K3_CUDA_INT8_DEQUANT=on K3_MOE=cuda K3_CUDA_EXPERT_CACHE_LAYERS=92 K3_CUDA_EXPERT_CACHE_RESERVE=2GiB K3_CUDA_EXPERT_CACHE=368 K3_CUDA_CACHE_TRIM=1 K3_CUDA_T1_FAST=1 K3_CUDA_T1_RECORD_ONCE=0 K3_CUDA_T1_SCRATCH=0 K3_CUDA_DIRECT_PREAD=0 K3_CUDA_UPLOAD_PROFILE=0 K3_CUDA_STAGE_SLOTS=1 K3_CUDA_UPLOAD_STREAM=0 K3_CUDA_GROUP_SIZE=0 K3_COMPILE=0 K3_SHORTCONV=auto K3_SHORTCONV_AUTO_MAX_T=1 K3_INT8_LM_HEAD=1 K3_NATIVE_INT8=on K3_INT8_LM_HEAD_MAX_T=1 K3_CUDA_INT8_GEMV_WARPS=1 K3_SPINE_STREAM_NOCACHE=1 K3_SPINE_RESIDENT_GB=0 K3_REQUIRE_SPINE_RESIDENT_LAYERS=0 K3_REQUIRE_SPINE_RESIDENT_BYTES=0"

configs=(
  "${common} K3_SPINE_PRELOAD_DEPTH=1"
  "${common} K3_SPINE_PRELOAD_DEPTH=2"
  "${common} K3_SPINE_PRELOAD_DEPTH=4"
)

# /proc/<pid>/io read_bytes approximates physical reads; rchar remains logical
# syscall traffic. bench.py records both without conflating their meanings.
echo "I/O rule: read_bytes approximates physical reads; rchar is logical I/O only" >&2
echo "evidence directory: ${output_dir}" >&2

exec "${python_bin}" "${root}/tools/bench.py" \
  --python "${python_bin}" \
  --runner "${root}/tools/kimi_run.py" \
  --configs "${configs[@]}" \
  --names packed-t2-spine-preload-depth1 packed-t2-spine-preload-depth2 packed-t2-spine-preload-depth4 \
  --order rotate \
  --reps 3 \
  --tokens 17 \
  --warmup-steps 2 \
  --timeout 1800 \
  --expect-token-ids "${expect_token_ids}" \
  --expect-text "${expect_text}" \
  --output-dir "${output_dir}"
