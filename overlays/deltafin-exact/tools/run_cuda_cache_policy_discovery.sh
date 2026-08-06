#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${DELTAFIN_PYTHON:-python3}"
output_dir="${1:-}"
[[ -n "$output_dir" ]] || { echo "usage: $0 OUTPUT_DIR" >&2; exit 2; }

cgroup_rel="$(awk -F: '$1=="0" {print $3}' /proc/self/cgroup)"
cgroup_root="/sys/fs/cgroup${cgroup_rel}"
[[ "$(<"${cgroup_root}/memory.max")" == 103079215104 ]] || {
  echo "requires user-systemd MemoryMax=96G" >&2; exit 76;
}
[[ "$(<"${cgroup_root}/memory.swap.max")" == 0 ]] || {
  echo "requires user-systemd MemorySwapMax=0" >&2; exit 76;
}
"$python_bin" "$root/tools/run_guarded_model.py" --check-only

# Reuse the historically validated c368 resource contract. Cache policy is the
# only changed variable; newer prefill/staging combinations are intentionally
# excluded because their first-route CUDA budget clamped c368 to zero.
common="K3_DEV=cuda K3_SPINE=int8 K3_DTYPE=fp32 K3_APPROX=0 K3_MOE=cuda K3_MOE_TOP_K=16 K3_REQUIRE_EXACT_FULL_MOE=1 K3_FAST_MOE=1 K3_FETCH=v2 K3_EXPERT_READ=pread K3_PREAD_NOCACHE=0 K3_PREAD_DIRECT=0 K3_PREAD_IO_URING=0 K3_PRELOAD=1 K3_PREFETCH=1 K3_EXPERT_PREFETCH=0 K3_SPINE_STREAM_NOCACHE=1 K3_SPINE_RESIDENT_GB=0 K3_CUDA_PREFILL_GROUPED=0 K3_CUDA_EXPERT_CACHE=368 K3_CUDA_EXPERT_CACHE_LAYERS=92 K3_CUDA_EXPERT_CACHE_RESERVE=2GiB K3_CUDA_CACHE_TRIM=1 K3_CUDA_T1_FAST=1 K3_CUDA_STAGE_SLOTS=1 K3_CUDA_UPLOAD_STREAM=0 K3_CUDA_UPLOAD_PROFILE=0 K3_CUDA_INT8_DEQUANT=on K3_INT8_LM_HEAD=1 K3_INT8_LM_HEAD_MAX_T=1 K3_NATIVE_INT8=on K3_INT8_KDA_QKV=0 K3_TEMPLATES=1 K3_SPEC=0 K3_UAG_DRAFT=off K3_SHORTCONV=auto K3_SHORTCONV_AUTO_MAX_T=1 K3_TRACE=off K3_COMPILE=0 K3_PROFILE=0 K3_PILOT=0 K3_REQUIRE_MIN_MEM_AVAILABLE_GIB=64 K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH=1 K3_REQUIRE_RUNTIME_IO=1"

exec "$python_bin" "$root/tools/bench.py" \
  --python "$python_bin" \
  --runner "$root/tools/run_guarded_model.py" \
  --configs \
    "$common K3_CUDA_CACHE_POLICY=layer_lru" \
    "$common K3_CUDA_CACHE_POLICY=layer_tinylfu" \
  --names layer-lru layer-tinylfu \
  --reps 1 \
  --tokens 8 \
  --warmup-steps 2 \
  --expect-token-ids '[17374,13,646,606,142957,37092,387,7081]' \
  --timeout 900 \
  --keep-going \
  --output-dir "$output_dir"
