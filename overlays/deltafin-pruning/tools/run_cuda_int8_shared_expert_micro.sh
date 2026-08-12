#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
output_dir="${1:?usage: $0 OUTPUT_DIR}"
python_bin="${K3_PYTHON:-python3}"

if [[ -e "${output_dir}" ]]; then
  echo "refusing existing output directory: ${output_dir}" >&2
  exit 2
fi
if [[ ! -x "${python_bin}" ]]; then
  echo "Python runtime is not executable: ${python_bin}" >&2
  exit 2
fi

protected_workload="$(pgrep -af "${DELTAFIN_PROTECTED_PROCESS_PATTERN:-a^}" || true)"
if [[ -n "${protected_workload}" ]]; then
  echo "protected workload active; shared-expert CUDA probe blocked" >&2
  echo "${protected_workload}" >&2
  exit 3
fi
full_model="$(pgrep -af '[k]imi_run.py|[r]un_guarded_model.py' || true)"
if [[ -n "${full_model}" ]]; then
  echo "Deltafin full-model process active; shared-expert CUDA probe blocked" >&2
  echo "${full_model}" >&2
  exit 3
fi

mem_available_kib="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
minimum_mem_kib=$((64 * 1024 * 1024))
if [[ -z "${mem_available_kib}" || "${mem_available_kib}" -lt "${minimum_mem_kib}" ]]; then
  echo "MemAvailable below 64 GiB safety gate" >&2
  exit 4
fi
disk_available_kib="$(df -Pk "${root}" | awk 'NR==2 {print $4}')"
minimum_disk_kib=$((20 * 1024 * 1024))
if [[ -z "${disk_available_kib}" || "${disk_available_kib}" -lt "${minimum_disk_kib}" ]]; then
  echo "disk free space below 20 GiB safety gate" >&2
  exit 4
fi

cgroup_rel="$(awk -F '::' '$1 == "0" {print $2}' /proc/self/cgroup)"
cgroup_dir="/sys/fs/cgroup/${cgroup_rel#/}"
memory_max="$(<"${cgroup_dir}/memory.max")"
swap_max="$(<"${cgroup_dir}/memory.swap.max")"
if [[ "${memory_max}" != "$((96 * 1024 * 1024 * 1024))" || "${swap_max}" != "0" ]]; then
  echo "requires user-systemd MemoryMax=96G and MemorySwapMax=0" >&2
  exit 4
fi

swap_free_before_kib="$(awk '/^SwapFree:/ {print $2}' /proc/meminfo)"
mkdir -p "${output_dir}"
export K3_CUDA_INT8_GEMV_WARPS=1

"${python_bin}" "${root}/tools/cuda_int8_shared_expert_benchmark.py" \
  --root "${root}" \
  --tokens 1 2 \
  --warmup 5 \
  --iterations 20 \
  --warps 1 \
  --output-json "${output_dir}/result.json" \
  --output-csv "${output_dir}/samples.csv" \
  >"${output_dir}/benchmark.stdout.log" \
  2>"${output_dir}/benchmark.stderr.log"

analysis_extra=()
if [[ -n "${K3_SHARED_BASELINE_TOKEN_MS:-}" && -n "${K3_SHARED_STAGE_MS_PER_TOKEN:-}" ]]; then
  analysis_extra+=(
    --baseline-token-ms "${K3_SHARED_BASELINE_TOKEN_MS}"
    --shared-expert-ms-per-token "${K3_SHARED_STAGE_MS_PER_TOKEN}"
  )
elif [[ -n "${K3_SHARED_BASELINE_TOKEN_MS:-}" || -n "${K3_SHARED_STAGE_MS_PER_TOKEN:-}" ]]; then
  echo "both full-model timing variables are required" >&2
  exit 5
fi

"${python_bin}" \
  "${root}/tools/summarize_cuda_int8_shared_expert_benchmark.py" \
  --result "${output_dir}/result.json" \
  --analysis "${output_dir}/analysis.json" \
  --summary "${output_dir}/ROUND_SUMMARY.md" \
  "${analysis_extra[@]}" \
  >"${output_dir}/analysis.stdout.log" \
  2>"${output_dir}/analysis.stderr.log"

swap_free_after_kib="$(awk '/^SwapFree:/ {print $2}' /proc/meminfo)"
if [[ -z "${swap_free_before_kib}" || -z "${swap_free_after_kib}" \
      || "${swap_free_after_kib}" -lt "${swap_free_before_kib}" ]]; then
  echo "global SwapFree decreased; evidence retained but candidate rejected" >&2
  exit 6
fi

echo "shared-expert microbenchmark evidence: ${output_dir}"
