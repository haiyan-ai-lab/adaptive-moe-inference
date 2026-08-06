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
available_kib="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
minimum_kib=$((48 * 1024 * 1024))
if (( available_kib < minimum_kib )); then
  echo "MemAvailable below 48 GiB: ${available_kib} KiB" >&2
  exit 5
fi

# Exact 2x2 cache/T=1 matrix. Every configuration retains all 896 routed
# experts, both shared experts, and the full top-16 route. Cache misses still
# load and execute the selected expert. Capacity 368 gives every one of the 92
# MoE layers exactly four resident slots while staying below the smallest
# generic-path capacity observed in the preceding campaign (469).
common="K3_DEV=cuda K3_SPINE=int8 K3_DTYPE=fp32 K3_APPROX=0 K3_MOE_TOP_K=16 K3_FAST_MOE=1 K3_FETCH=v2 K3_EXPERT_READ=pread K3_PREAD_NOCACHE=0 K3_PRELOAD=1 K3_PREFETCH=1 K3_EXPERT_PREFETCH=0 K3_PILOT=0 K3_SPEC=0 K3_UAG_DRAFT=off K3_TEMPLATES=1 K3_TRACE=off K3_PROFILE=0 K3_INT8_KDA_QKV=0 K3_MLA_QUERY_ALIAS=0 K3_CUDA_INT8_DEQUANT=off K3_MOE=cuda K3_CUDA_EXPERT_CACHE_LAYERS=92 K3_CUDA_EXPERT_CACHE_RESERVE=4GiB K3_CUDA_CACHE_TRIM=0"

exec "${python_bin}" "${root}/tools/bench.py" \
  --python "${python_bin}" \
  --runner "${root}/tools/kimi_run.py" \
  --configs \
    "${common} K3_CUDA_EXPERT_CACHE=0 K3_CUDA_T1_FAST=0" \
    "${common} K3_CUDA_EXPERT_CACHE=368 K3_CUDA_T1_FAST=0" \
    "${common} K3_CUDA_EXPERT_CACHE=368 K3_CUDA_T1_FAST=1" \
    "${common} K3_CUDA_EXPERT_CACHE=0 K3_CUDA_T1_FAST=1" \
  --names c0-generic c368-generic c368-t1 c0-t1 \
  --order rotate \
  --reps 5 \
  --tokens 6 \
  --warmup-steps 1 \
  --timeout 900 \
  --expect-token-ids '[17374,13,646,606,142957,37092]' \
  --expect-text ' Paris. The Eiffel Tower' \
  --keep-going \
  --output-dir "${output_dir}"
