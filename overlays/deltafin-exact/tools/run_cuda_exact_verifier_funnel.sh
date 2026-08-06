#!/usr/bin/env bash
# Exact B-A-B discovery: safe T2 verifier versus max-width T4 verifier.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
py=${DELTAFIN_PYTHON:-python3}
out=${1:?"usage: $0 OUTPUT_DIR [t4|t8]"}
mode=${2:-t4}

case "$mode" in
  t4) depth=3 ; candidate_name=verify-t4-rerun ;;
  t8) depth=7 ; candidate_name=verify-t8-rerun ;;
  *) echo "mode must be t4 or t8" >&2; exit 2 ;;
esac

[[ ! -e "$out" ]] || { echo "output directory already exists: $out" >&2; exit 2; }
if pgrep -af "${DELTAFIN_PROTECTED_PROCESS_PATTERN:-a^}" >/dev/null; then
  echo 'protected MusicGen process present' >&2
  exit 75
fi
if pgrep -af '[k]imi_run.py' >/dev/null; then
  echo 'Kimi process already present' >&2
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
[[ -r "$memory_max" && "$(<"$memory_max")" == $((96 * 1024**3)) ]] || {
  echo 'requires user-systemd MemoryMax=96G' >&2
  exit 76
}
[[ -r "$swap_max" && "$(<"$swap_max")" == 0 ]] || {
  echo 'requires user-systemd MemorySwapMax=0' >&2
  exit 76
}

"$py" "$root/tools/run_guarded_model.py" --check-only

common='K3_DEV=cuda K3_SPINE=int8 K3_DTYPE=fp32 K3_APPROX=0 K3_MOE_TOP_K=16 K3_REQUIRE_EXACT_FULL_MOE=1 K3_REQUIRE_RUNTIME_IO=1 K3_REQUIRE_MIN_MEM_AVAILABLE_GIB=48 K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH=1 K3_FAST_MOE=1 K3_FETCH=v2 K3_EXPERT_READ=pread K3_PREAD_NOCACHE=0 K3_PREAD_WORKERS=8 K3_PREAD_MAX_FREE=40 K3_PREAD_DEPTH=2 K3_PREAD_RING=1 K3_PRELOAD=1 K3_PREFETCH=1 K3_EXPERT_PREFETCH=0 K3_PILOT=0 K3_SPEC=1 K3_SPEC_ADAPT=0 K3_SPEC_ROLLBACK=rerun K3_SPEC_AUDIT=1 K3_REQUIRE_SPEC_PASSES=1 K3_REQUIRE_SPEC_DRAFTED=1 K3_REQUIRE_SPEC_ACCEPTED=1 K3_UAG_DRAFT=off K3_TEMPLATES=1 K3_TRACE=off K3_PROFILE=0 K3_INT8_KDA_QKV=0 K3_MLA_QUERY_ALIAS=0 K3_CUDA_INT8_DEQUANT=on K3_MOE=cuda K3_CUDA_EXPERT_CACHE_LAYERS=92 K3_CUDA_EXPERT_CACHE_RESERVE=2GiB K3_CUDA_EXPERT_CACHE=0 K3_CUDA_CACHE_TRIM=1 K3_CUDA_T1_FAST=1 K3_CUDA_T1_RECORD_ONCE=0 K3_CUDA_T1_SCRATCH=0 K3_CUDA_DIRECT_PREAD=0 K3_CUDA_UPLOAD_PROFILE=1 K3_CUDA_STAGE_SLOTS=2 K3_CUDA_UPLOAD_STREAM=1 K3_CUDA_GROUP_SIZE=0 K3_COMPILE=0 K3_SHORTCONV=auto K3_SHORTCONV_AUTO_MAX_T=1 K3_INT8_LM_HEAD=1 K3_NATIVE_INT8=on K3_INT8_LM_HEAD_MAX_T=1 K3_CUDA_INT8_GEMV_WARPS=1 K3_SPINE_STREAM_NOCACHE=1 K3_SPINE_RESIDENT_GB=0 K3_REQUIRE_SPINE_RESIDENT_LAYERS=0 K3_REQUIRE_SPINE_RESIDENT_BYTES=0 K3_SPINE_PRELOAD_DEPTH=2 K3_CUDA_PREFILL_GROUPED=1 K3_CUDA_PREFILL_GROUP_SIZE=4 K3_CUDA_PREFILL_SLOTS=4 K3_CUDA_PREFILL_COMPLETION_ORDER=0 K3_CUDA_UMA_DIRECT_VIEW=0'
baseline="$common K3_SPEC_DEPTH=1"
candidate="$common K3_SPEC_DEPTH=$depth"

cd "$root"
exec "$py" tools/bench.py \
  --python "$py" \
  --runner "$root/tools/run_guarded_model.py" \
  --configs "$baseline" "$candidate" "$baseline" \
  --names verify-t2-start "$candidate_name" verify-t2-end \
  --reps 1 --order fixed \
  --prompt 'The capital of France is' \
  --tokens 17 --warmup-steps 2 --timeout 1800 \
  --expect-token-ids '[17374,13,646,606,142957,37092,387,7081,306,17374,13,646,14715,91527,16575,387,1280]' \
  --expect-text ' Paris. The Eiffel Tower is located in Paris. The Louvre Museum is also' \
  --keep-going \
  --output-dir "$out"
