#!/usr/bin/env bash
# One exact full93 A/B: sequential shared stage vs prewarmed resident + overlap.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
py=${DELTAFIN_PYTHON:-python3}
out=${1:?"usage: $0 OUTPUT_DIR [ab|factorial|confirm-resident]"}
mode=${2:-ab}
[[ "$mode" == ab || "$mode" == factorial || "$mode" == confirm-resident ]] || {
  echo "mode must be ab, factorial, or confirm-resident" >&2
  exit 2
}

[[ ! -e "$out" ]] || { echo "output directory already exists: $out" >&2; exit 2; }
[[ -x "$py" ]] || { echo "Deltafin Python unavailable" >&2; exit 2; }
if pgrep -af "${DELTAFIN_PROTECTED_PROCESS_PATTERN:-a^}" >/dev/null; then
  echo "protected MusicGen process present" >&2
  exit 75
fi
if pgrep -af '[k]imi_run.py|[f]ixed_batch_decode.py' >/dev/null; then
  echo "Kimi process already present" >&2
  exit 75
fi
available_kib=$(awk '/MemAvailable:/ {print $2; exit}' /proc/meminfo)
(( available_kib >= 64 * 1024 * 1024 )) || {
  echo "MemAvailable below 64 GiB: ${available_kib} KiB" >&2
  exit 75
}
cgroup_rel=$(awk -F: '$1 == "0" {print $3; exit}' /proc/self/cgroup)
memory_max="/sys/fs/cgroup${cgroup_rel}/memory.max"
swap_max="/sys/fs/cgroup${cgroup_rel}/memory.swap.max"
[[ -r "$memory_max" && "$(<"$memory_max")" == $((100 * 1024**3)) ]] || {
  echo "requires user-systemd MemoryMax=100G" >&2
  exit 76
}
[[ -r "$swap_max" && "$(<"$swap_max")" == 0 ]] || {
  echo "requires user-systemd MemorySwapMax=0" >&2
  exit 76
}

export DELTAFIN_MEMORY_MAX_GIB=100
"$py" "$root/tools/run_guarded_model.py" --check-only

# Both cells retain 93 blocks, all 896 routed experts, both shared experts,
# Top-16, FP32 activation/accumulation and the same native packed kernels.
# Candidate changes only host residency plus side-stream scheduling.
common='DELTAFIN_MEMORY_MAX_GIB=100 K3_DEV=cuda K3_SPINE=int8 K3_DTYPE=fp32 K3_APPROX=0 K3_MOE_TOP_K=16 K3_REQUIRE_EXACT_FULL_MOE=1 K3_REQUIRE_RUNTIME_IO=1 K3_REQUIRE_MIN_MEM_AVAILABLE_GIB=48 K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH=0 K3_FAST_MOE=1 K3_FETCH=v2 K3_EXPERT_READ=pread K3_PREAD_NOCACHE=0 K3_PREAD_WORKERS=8 K3_PREAD_MAX_FREE=40 K3_PREAD_RING=1 K3_PREAD_DEPTH=2 K3_PRELOAD=1 K3_PREFETCH=1 K3_EXPERT_PREFETCH=0 K3_PILOT=0 K3_SPEC=0 K3_SPEC_AUDIT=1 K3_UAG_DRAFT=off K3_TEMPLATES=1 K3_TRACE=off K3_PROFILE=0 K3_INT8_KDA_QKV=0 K3_MLA_QUERY_ALIAS=0 K3_CUDA_INT8_DEQUANT=on K3_MOE=cuda K3_CUDA_EXPERT_CACHE_LAYERS=92 K3_CUDA_EXPERT_CACHE_RESERVE=2GiB K3_CUDA_EXPERT_CACHE=368 K3_CUDA_CACHE_TRIM=1 K3_CUDA_T1_FAST=1 K3_CUDA_T1_RECORD_ONCE=0 K3_CUDA_T1_SCRATCH=0 K3_CUDA_DIRECT_PREAD=0 K3_CUDA_UPLOAD_PROFILE=1 K3_CUDA_STAGE_SLOTS=2 K3_CUDA_UPLOAD_STREAM=1 K3_CUDA_GROUP_SIZE=0 K3_COMPILE=0 K3_SHORTCONV=auto K3_SHORTCONV_AUTO_MAX_T=1 K3_INT8_LM_HEAD=1 K3_NATIVE_INT8=on K3_INT8_LM_HEAD_MAX_T=1 K3_CUDA_INT8_GEMV_WARPS=1 K3_INT8_SHARED_EXPERTS=1 K3_INT8_SHARED_MAX_T=64 K3_INT8_SHARED_STAGE_SYNC=event K3_SPINE_STREAM_NOCACHE=1 K3_SPINE_RESIDENT_GB=0 K3_REQUIRE_SPINE_RESIDENT_LAYERS=0 K3_REQUIRE_SPINE_RESIDENT_BYTES=0 K3_SPINE_PRELOAD_DEPTH=2 K3_CUDA_PREFILL_GROUPED=1 K3_CUDA_PREFILL_GROUP_SIZE=4 K3_CUDA_PREFILL_SLOTS=4 K3_CUDA_PREFILL_COMPLETION_ORDER=0'
baseline="$common K3_INT8_SHARED_OVERLAP=0 K3_SHARED_RESIDENT_GB=0 K3_PREWARM_SHARED_RESIDENT=0 K3_SHARED_RESIDENT_PREWARM_NOCACHE=0 K3_REQUIRE_SHARED_RESIDENT_BYTES=0 K3_REQUIRE_SHARED_RESIDENT_ENTRIES=0 K3_REQUIRE_SHARED_RESIDENT_LAYERS=0"
candidate="$common K3_INT8_SHARED_OVERLAP=1 K3_SHARED_RESIDENT_GB=12 K3_PREWARM_SHARED_RESIDENT=1 K3_SHARED_RESIDENT_PREWARM_NOCACHE=1 K3_REQUIRE_SHARED_RESIDENT_BYTES=12158672896 K3_REQUIRE_SHARED_RESIDENT_ENTRIES=552 K3_REQUIRE_SHARED_RESIDENT_LAYERS=92"
resident_only="$common K3_INT8_SHARED_OVERLAP=0 K3_SHARED_RESIDENT_GB=12 K3_PREWARM_SHARED_RESIDENT=1 K3_SHARED_RESIDENT_PREWARM_NOCACHE=1 K3_REQUIRE_SHARED_RESIDENT_BYTES=12158672896 K3_REQUIRE_SHARED_RESIDENT_ENTRIES=552 K3_REQUIRE_SHARED_RESIDENT_LAYERS=92"
overlap_only="$common K3_INT8_SHARED_OVERLAP=1 K3_SHARED_RESIDENT_GB=0 K3_PREWARM_SHARED_RESIDENT=0 K3_SHARED_RESIDENT_PREWARM_NOCACHE=0 K3_REQUIRE_SHARED_RESIDENT_BYTES=0 K3_REQUIRE_SHARED_RESIDENT_ENTRIES=0 K3_REQUIRE_SHARED_RESIDENT_LAYERS=0"

reps=1
order=fixed
cache_isolation=()
if [[ "$mode" == factorial ]]; then
  configs=("$resident_only" "$overlap_only")
  names=(resident-only overlap-only)
elif [[ "$mode" == confirm-resident ]]; then
  # Three paired rotations: B-A / A-B / B-A.  Overlap stays disabled so
  # shared host residency is the only performance factor under test.
  configs=("$baseline" "$resident_only")
  names=(sequential resident-only)
  reps=3
  order=rotate
  cache_isolation=(--evict-flat-file-cache-dir "$root/k3-experts")
else
  configs=("$baseline" "$candidate")
  names=(sequential resident-overlap)
fi

cd "$root"
exec "$py" tools/bench.py \
  --python "$py" \
  --runner "$root/tools/run_guarded_model.py" \
  --configs "${configs[@]}" \
  --names "${names[@]}" \
  --reps "$reps" --order "$order" \
  --tokens 6 --warmup-steps 2 --timeout 1800 \
  --expect-token-ids '[17374,13,646,606,142957,37092]' \
  --expect-text ' Paris. The Eiffel Tower' \
  --keep-going \
  "${cache_isolation[@]}" \
  --output-dir "$out"
