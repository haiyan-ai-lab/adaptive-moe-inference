#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${DELTAFIN_PYTHON:-python3}"
output_dir="${1:-}"
guarded_runner="${root}/tools/run_guarded_model.py"
summarizer="${root}/tools/summarize_upload_stream_campaign.py"

if [[ -z "${output_dir}" ]]; then
  echo "usage: $0 OUTPUT_DIR" >&2
  exit 2
fi
if [[ ! -x "${python_bin}" ]]; then
  echo "Deltafin Python is not executable: ${python_bin}" >&2
  exit 2
fi
if [[ ! -f "${guarded_runner}" ]]; then
  echo "guarded model runner is missing: ${guarded_runner}" >&2
  exit 2
fi
if [[ ! -f "${summarizer}" ]]; then
  echo "upload-stream summarizer is missing: ${summarizer}" >&2
  exit 2
fi
if [[ -e "${output_dir}" ]]; then
  echo "output directory already exists: ${output_dir}" >&2
  exit 2
fi

readonly expect_token_ids='[17374,13,646,606,142957,37092,387,7081,306,17374,13,646,14715,91527,16575,387,1280]'
readonly expect_text=' Paris. The Eiffel Tower is located in Paris. The Louvre Museum is also'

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
available_kib="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
minimum_kib=$((64 * 1024 * 1024))
if (( available_kib < minimum_kib )); then
  echo "MemAvailable below 64 GiB: ${available_kib} KiB" >&2
  exit 5
fi

cgroup_rel="$(awk -F: '$1 == "0" {print $3}' /proc/self/cgroup)"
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

"${python_bin}" "${guarded_runner}" --check-only

# Fixed current exact I/O substrate. Group4 is held fixed because the c0
# pipeline matrix reduced expert_fetch there; this experiment isolates whether
# asynchronous H2D and a second slot remove its preload_wait counterforce.
# c0 preserves the 64 GiB admission floor. Expert files remain Linux-page-cache
# eligible; all 896 routed experts, both shared experts and Top-16 remain.
unset K3_SPINE_CACHE_GB
clear_inherited_k3_environment() {
  local key
  while IFS= read -r key; do
    [[ "${key}" == K3_* ]] && unset "${key}"
  done < <(compgen -e)
  # Last exported key may not start with K3_.  Do not let that predicate's
  # false status terminate this exact campaign under `set -e`.
  return 0
}
clear_inherited_k3_environment
common="K3_DEV=cuda K3_SPINE=int8 K3_DTYPE=fp32 K3_APPROX=0 K3_MOE_TOP_K=16 K3_REQUIRE_EXACT_FULL_MOE=1 K3_REQUIRE_RUNTIME_IO=1 K3_REQUIRE_MIN_MEM_AVAILABLE_GIB=64 K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH=1 K3_FAST_MOE=1 K3_FETCH=v2 K3_EXPERT_READ=pread K3_PREAD_NOCACHE=0 K3_PREAD_WORKERS=8 K3_PREAD_MAX_FREE=40 K3_PREAD_DEPTH=2 K3_PRELOAD=1 K3_PREFETCH=1 K3_EXPERT_PREFETCH=0 K3_PILOT=0 K3_SPEC=1 K3_SPEC_DEPTH=1 K3_SPEC_ROLLBACK=replay K3_SPEC_AUDIT=1 K3_REQUIRE_SPEC_PASSES=1 K3_REQUIRE_SPEC_DRAFTED=1 K3_REQUIRE_SPEC_ACCEPTED=1 K3_REQUIRE_SPEC_FULL_ACCEPTS=1 K3_UAG_DRAFT=off K3_TEMPLATES=1 K3_TRACE=off K3_PROFILE=0 K3_INT8_KDA_QKV=0 K3_MLA_QUERY_ALIAS=0 K3_CUDA_INT8_DEQUANT=on K3_MOE=cuda K3_CUDA_EXPERT_CACHE_LAYERS=92 K3_CUDA_EXPERT_CACHE_RESERVE=2GiB K3_CUDA_EXPERT_CACHE=0 K3_CUDA_CACHE_TRIM=1 K3_CUDA_T1_FAST=1 K3_CUDA_T1_RECORD_ONCE=0 K3_CUDA_T1_SCRATCH=0 K3_CUDA_DIRECT_PREAD=0 K3_CUDA_UPLOAD_PROFILE=0 K3_CUDA_GROUP_SIZE=4 K3_PREAD_RING=0 K3_COMPILE=0 K3_SHORTCONV=auto K3_SHORTCONV_AUTO_MAX_T=1 K3_INT8_LM_HEAD=1 K3_NATIVE_INT8=on K3_INT8_LM_HEAD_MAX_T=1 K3_CUDA_INT8_GEMV_WARPS=1 K3_SPINE_STREAM_NOCACHE=1 K3_SPINE_RESIDENT_GB=0 K3_REQUIRE_SPINE_RESIDENT_LAYERS=0 K3_REQUIRE_SPINE_RESIDENT_BYTES=0 K3_SPINE_PRELOAD_DEPTH=2"

# One-variable path: A->B changes only upload stream; B->C changes only stage
# depth. This reveals whether the second 17.55 MB pinned slot has real value.
configs=(
  "${common} K3_CUDA_STAGE_SLOTS=1 K3_CUDA_UPLOAD_STREAM=0"
  "${common} K3_CUDA_STAGE_SLOTS=1 K3_CUDA_UPLOAD_STREAM=1"
  "${common} K3_CUDA_STAGE_SLOTS=2 K3_CUDA_UPLOAD_STREAM=1"
)

echo "I/O rule: read_bytes approximates physical storage; rchar counts logical syscall bytes" >&2

benchmark_status=0
"${python_bin}" "${root}/tools/bench.py" \
  --python "${python_bin}" \
  --runner "${guarded_runner}" \
  --configs "${configs[@]}" \
  --names upload-a-g4-1stage upload-b-g4-stream-1stage upload-c-g4-stream-2stage \
  --order rotate \
  --reps 3 \
  --tokens 17 \
  --warmup-steps 2 \
  --timeout 1800 \
  --expect-token-ids "${expect_token_ids}" \
  --expect-text "${expect_text}" \
  --output-dir "${output_dir}" || benchmark_status=$?

summary_status=0
"${python_bin}" "${summarizer}" "${output_dir}" \
  --output "${output_dir}/upload-stream-analysis.json" \
  --summary "${output_dir}/ROUND_SUMMARY.md" || summary_status=$?

if (( benchmark_status != 0 )); then
  exit "${benchmark_status}"
fi
exit "${summary_status}"
