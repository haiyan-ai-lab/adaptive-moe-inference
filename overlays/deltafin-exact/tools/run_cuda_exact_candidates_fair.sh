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

# Avoid duplicate anonymous spine caching. This matrix changes only CUDA
# T=1 bookkeeping/staging candidates; spine fixed-page residency stays off.
unset K3_SPINE_CACHE_GB

# Exact invariants: every one of 896 routed experts remains addressable, both
# shared experts run, and every selected top-16 route is executed. Cache 368 is
# four slots in every one of 92 MoE layers. A 2 GiB explicit reserve plus the
# opt-in one-shot allocator trim is the currently verified way to prevent
# capacity clamp under this desktop's variable unified-memory pressure.
common="K3_DEV=cuda K3_SPINE=int8 K3_DTYPE=fp32 K3_APPROX=0 K3_MOE_TOP_K=16 K3_REQUIRE_EXACT_FULL_MOE=1 K3_REQUIRE_RUNTIME_IO=1 K3_FAST_MOE=1 K3_FETCH=v2 K3_EXPERT_READ=pread K3_PREAD_NOCACHE=0 K3_PRELOAD=1 K3_PREFETCH=1 K3_EXPERT_PREFETCH=0 K3_PILOT=0 K3_SPEC=0 K3_UAG_DRAFT=off K3_TEMPLATES=1 K3_TRACE=off K3_PROFILE=0 K3_INT8_KDA_QKV=0 K3_MLA_QUERY_ALIAS=0 K3_CUDA_INT8_DEQUANT=off K3_MOE=cuda K3_CUDA_EXPERT_CACHE_LAYERS=92 K3_CUDA_EXPERT_CACHE_RESERVE=2GiB K3_CUDA_EXPERT_CACHE=368 K3_CUDA_CACHE_TRIM=1 K3_CUDA_T1_FAST=1 K3_SPINE_STREAM_NOCACHE=0 K3_SPINE_RESIDENT_GB=0"
configs=(
  "${common} K3_CUDA_T1_RECORD_ONCE=0 K3_CUDA_T1_SCRATCH=0 K3_CUDA_DIRECT_PREAD=0"
  "${common} K3_CUDA_T1_RECORD_ONCE=1 K3_CUDA_T1_SCRATCH=0 K3_CUDA_DIRECT_PREAD=0"
  "${common} K3_CUDA_T1_RECORD_ONCE=1 K3_CUDA_T1_SCRATCH=1 K3_CUDA_DIRECT_PREAD=0"
  "${common} K3_CUDA_T1_RECORD_ONCE=1 K3_CUDA_T1_SCRATCH=1 K3_CUDA_DIRECT_PREAD=1"
)

# read_bytes is the physical-read approximation. rchar remains separately
# reported logical syscall traffic and is never treated as disk bytes.
exec "${python_bin}" "${root}/tools/bench.py" \
  --python "${python_bin}" \
  --runner "${root}/tools/kimi_run.py" \
  --configs "${configs[@]}" \
  --names baseline record-once record-scratch record-scratch-direct \
  --order rotate \
  --reps 3 \
  --tokens 10 \
  --warmup-steps 2 \
  --timeout 1200 \
  --expect-token-ids '[17374,13,646,606,142957,37092,387,7081,306,17374]' \
  --expect-text ' Paris. The Eiffel Tower is located in Paris' \
  --keep-going \
  --output-dir "${output_dir}"
