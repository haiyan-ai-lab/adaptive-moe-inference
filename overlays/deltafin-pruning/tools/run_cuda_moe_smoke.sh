#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${DELTAFIN_PYTHON:-python3}"
output_dir="${1:-}"

if [[ -z "${output_dir}" ]]; then
  echo "usage: $0 OUTPUT_DIR" >&2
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
for required in \
  "${python_bin}" \
  "${root}/tools/libcudamoe.so" \
  "${root}/k3-experts" \
  "${root}/k3-resident" \
  "${root}/k3-resident-int8"; do
  if [[ ! -e "${required}" ]]; then
    echo "missing required path: ${required}" >&2
    exit 4
  fi
done

available_kib="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
minimum_kib=$((32 * 1024 * 1024))
if (( available_kib < minimum_kib )); then
  echo "MemAvailable below 32 GiB: ${available_kib} KiB" >&2
  exit 5
fi

common="K3_DEV=cuda K3_SPINE=int8 K3_DTYPE=fp32 K3_APPROX=0 K3_MOE_TOP_K=16 K3_FAST_MOE=1 K3_FETCH=v2 K3_EXPERT_READ=pread K3_PREAD_NOCACHE=0 K3_PRELOAD=1 K3_PREFETCH=1 K3_EXPERT_PREFETCH=0 K3_PILOT=0 K3_SPEC=0 K3_UAG_DRAFT=off K3_TEMPLATES=1 K3_TRACE=off K3_PROFILE=0 K3_INT8_KDA_QKV=0 K3_MLA_QUERY_ALIAS=0 K3_CUDA_INT8_DEQUANT=off"
cpu="${common} K3_MOE=cpu K3_CPU_MOE_BATCH=1"
cuda_common="${common} K3_MOE=cuda K3_CUDA_EXPERT_CACHE=0 K3_CUDA_EXPERT_CACHE_LAYERS=92 K3_CUDA_EXPERT_CACHE_RESERVE=24GiB"

exec "${python_bin}" "${root}/tools/bench.py" \
  --python "${python_bin}" \
  --runner "${root}/tools/kimi_run.py" \
  --configs \
    "${cpu}" \
    "${cuda_common} K3_CUDA_T1_FAST=0" \
    "${cuda_common} K3_CUDA_T1_FAST=1" \
  --names cpu-moe cuda-generic-c0 cuda-t1-c0 \
  --reps 1 \
  --tokens 4 \
  --warmup-steps 1 \
  --timeout 7200 \
  --keep-going \
  --output-dir "${output_dir}"
