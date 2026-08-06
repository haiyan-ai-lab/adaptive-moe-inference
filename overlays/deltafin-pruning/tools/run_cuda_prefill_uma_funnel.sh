#!/usr/bin/env bash
# Exact B-A-B discovery for mapped-host transient Prefill misses on GB10 UMA.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
py=${DELTAFIN_PYTHON:-python3}
out=${1:?"usage: $0 OUTPUT_DIR"}
hostmap=${K3_CUDA_HOSTMAP_LIB:-$root/bench-results/cuda-uma-mapped-poc-20260801T152625Z/libcudahostmap_poc.so}

[[ ! -e "$out" ]] || { echo "output directory already exists: $out" >&2; exit 2; }
[[ -f "$hostmap" ]] || { echo "missing host-map library: $hostmap" >&2; exit 2; }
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

common='K3_DEV=cuda K3_SPINE=int8 K3_DTYPE=fp32 K3_APPROX=0 K3_MOE_TOP_K=16 K3_REQUIRE_EXACT_FULL_MOE=1 K3_REQUIRE_RUNTIME_IO=1 K3_REQUIRE_MIN_MEM_AVAILABLE_GIB=48 K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH=1 K3_FAST_MOE=1 K3_FETCH=v2 K3_EXPERT_READ=pread K3_PREAD_NOCACHE=0 K3_PREAD_WORKERS=8 K3_PREAD_MAX_FREE=40 K3_PREAD_DEPTH=2 K3_PREAD_RING=1 K3_PRELOAD=1 K3_PREFETCH=1 K3_EXPERT_PREFETCH=0 K3_PILOT=0 K3_SPEC=0 K3_SPEC_AUDIT=1 K3_UAG_DRAFT=off K3_TEMPLATES=1 K3_TRACE=off K3_PROFILE=0 K3_INT8_KDA_QKV=0 K3_MLA_QUERY_ALIAS=0 K3_CUDA_INT8_DEQUANT=on K3_MOE=cuda K3_CUDA_EXPERT_CACHE_LAYERS=92 K3_CUDA_EXPERT_CACHE_RESERVE=2GiB K3_CUDA_EXPERT_CACHE=0 K3_CUDA_CACHE_TRIM=1 K3_CUDA_T1_FAST=0 K3_CUDA_T1_RECORD_ONCE=0 K3_CUDA_T1_SCRATCH=0 K3_CUDA_DIRECT_PREAD=0 K3_CUDA_UPLOAD_PROFILE=1 K3_CUDA_STAGE_SLOTS=2 K3_CUDA_UPLOAD_STREAM=1 K3_CUDA_GROUP_SIZE=0 K3_COMPILE=0 K3_SHORTCONV=auto K3_SHORTCONV_AUTO_MAX_T=1 K3_INT8_LM_HEAD=1 K3_NATIVE_INT8=on K3_INT8_LM_HEAD_MAX_T=1 K3_CUDA_INT8_GEMV_WARPS=1 K3_SPINE_STREAM_NOCACHE=1 K3_SPINE_RESIDENT_GB=0 K3_REQUIRE_SPINE_RESIDENT_LAYERS=0 K3_REQUIRE_SPINE_RESIDENT_BYTES=0 K3_SPINE_PRELOAD_DEPTH=2 K3_CUDA_PREFILL_GROUPED=1 K3_CUDA_PREFILL_GROUP_SIZE=4 K3_CUDA_PREFILL_SLOTS=4 K3_CUDA_PREFILL_COMPLETION_ORDER=0'
baseline="$common K3_CUDA_UMA_DIRECT_VIEW=0 K3_CUDA_UMA_SLOTS=16"
candidate="$common K3_CUDA_UMA_DIRECT_VIEW=1 K3_CUDA_UMA_SLOTS=16 K3_CUDA_HOSTMAP_LIB=$hostmap"

cd "$root"
exec "$py" tools/bench.py \
  --python "$py" \
  --runner "$root/tools/run_guarded_model.py" \
  --configs "$baseline" "$candidate" "$baseline" \
  --names baseline-start uma-mapped16 baseline-end \
  --reps 1 --order fixed \
  --prompt '用不超过20个中文字符回答：什么是双因素认证？' \
  --chat --chat-no-thinking \
  --tokens 1 --warmup-steps 0 --timeout 1800 \
  --expect-token-ids '[38181]' --expect-text '双重' \
  --keep-going \
  --output-dir "$out"
