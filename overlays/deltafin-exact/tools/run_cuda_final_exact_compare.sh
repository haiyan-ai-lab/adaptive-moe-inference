#!/usr/bin/env bash
# Final reproducible CPU / original-CUDA / accepted-exact-CUDA comparison.
# Invoke only from a transient user systemd service with MemoryMax=96G and
# MemorySwapMax=0.  Each child additionally fails closed on protected audio,
# concurrent Kimi, swap growth, output drift, or loss of full-MoE exactness.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
py=${DELTAFIN_PYTHON:-python3}
out=${1:?"usage: $0 OUTPUT_DIR"}

if pgrep -af "${DELTAFIN_PROTECTED_PROCESS_PATTERN:-a^}" >/dev/null; then
  echo 'protected MusicGen process present; refusing final comparison' >&2
  exit 75
fi
if pgrep -af '[k]imi_run.py' >/dev/null; then
  echo 'Kimi process already present; refusing concurrent comparison' >&2
  exit 75
fi
available_kib=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)
if (( available_kib < 64 * 1024 * 1024 )); then
  echo "MemAvailable below 64 GiB: ${available_kib} KiB" >&2
  exit 75
fi
if [[ -e "$out" ]]; then
  echo "output directory already exists: $out" >&2
  exit 2
fi
mkdir -p "$(dirname -- "$out")"

# Invariant model semantics: all 896 routed experts, 2 shared experts, Top-16,
# FP32 activation/accumulation, no approximation.  c0 avoids an unproven GPU
# cache capacity claim.  The shell admission gate above requires 64 GiB before
# any child starts.  During a valid 96-GiB/zero-swap run, unified/file memory
# can temporarily reduce MemAvailable; retain a 48-GiB runtime floor instead
# of invalidating a healthy CPU reference solely for using its own budget.
# Performance oracle is raw continuation by design; chat-quality oracles stay
# separate and are not used for TPS.
common='K3_DEV=cuda K3_SPINE=int8 K3_DTYPE=fp32 K3_APPROX=0 K3_MOE_TOP_K=16 K3_REQUIRE_EXACT_FULL_MOE=1 K3_REQUIRE_RUNTIME_IO=1 K3_REQUIRE_MIN_MEM_AVAILABLE_GIB=48 K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH=1 K3_FAST_MOE=1 K3_FETCH=v2 K3_EXPERT_READ=pread K3_PREAD_NOCACHE=0 K3_PREAD_WORKERS=8 K3_PREAD_MAX_FREE=40 K3_PREAD_DEPTH=2 K3_PRELOAD=1 K3_PREFETCH=1 K3_EXPERT_PREFETCH=0 K3_PILOT=0 K3_SPEC=0 K3_SPEC_AUDIT=1 K3_UAG_DRAFT=off K3_TEMPLATES=1 K3_TRACE=off K3_PROFILE=0 K3_INT8_KDA_QKV=0 K3_MLA_QUERY_ALIAS=0 K3_CUDA_EXPERT_CACHE_LAYERS=92 K3_CUDA_EXPERT_CACHE_RESERVE=2GiB K3_CUDA_EXPERT_CACHE=0 K3_CUDA_CACHE_TRIM=1 K3_CUDA_DIRECT_PREAD=0 K3_CUDA_UPLOAD_PROFILE=0 K3_COMPILE=0 K3_SHORTCONV=auto K3_SHORTCONV_AUTO_MAX_T=1 K3_SPINE_STREAM_NOCACHE=1 K3_SPINE_RESIDENT_GB=0 K3_REQUIRE_SPINE_RESIDENT_LAYERS=0 K3_REQUIRE_SPINE_RESIDENT_BYTES=0 K3_SPINE_PRELOAD_DEPTH=2'

cpu_original="$common K3_MOE=cpu K3_CPU_MOE_BATCH=1 K3_CUDA_INT8_DEQUANT=off K3_INT8_LM_HEAD=0 K3_CUDA_T1_FAST=0 K3_CUDA_T1_RECORD_ONCE=0 K3_CUDA_T1_SCRATCH=0 K3_CUDA_GROUP_SIZE=0 K3_CUDA_STAGE_SLOTS=1 K3_CUDA_UPLOAD_STREAM=0"
cuda_original="$common K3_MOE=cuda K3_CUDA_INT8_DEQUANT=off K3_INT8_LM_HEAD=0 K3_CUDA_T1_FAST=0 K3_CUDA_T1_RECORD_ONCE=0 K3_CUDA_T1_SCRATCH=0 K3_CUDA_GROUP_SIZE=0 K3_CUDA_STAGE_SLOTS=1 K3_CUDA_UPLOAD_STREAM=0"
cuda_final="$common K3_MOE=cuda K3_CUDA_INT8_DEQUANT=on K3_INT8_LM_HEAD=1 K3_NATIVE_INT8=on K3_INT8_LM_HEAD_MAX_T=1 K3_CUDA_INT8_GEMV_WARPS=1 K3_CUDA_T1_FAST=1 K3_CUDA_T1_RECORD_ONCE=0 K3_CUDA_T1_SCRATCH=0 K3_CUDA_GROUP_SIZE=4 K3_PREAD_RING=1 K3_CUDA_STAGE_SLOTS=2 K3_CUDA_UPLOAD_STREAM=1 K3_CUDA_UPLOAD_PROFILE=1 K3_CUDA_PREFILL_GROUPED=1 K3_CUDA_PREFILL_GROUP_SIZE=4 K3_CUDA_PREFILL_SLOTS=4 K3_CUDA_PREFILL_COMPLETION_ORDER=0 K3_CUDA_UMA_DIRECT_VIEW=0"

cd "$root"
if [[ "${K3_FINAL_CONTINUATION_R4:-0}" == 1 ]]; then
  # r4 was safely paused after four valid children by a higher-priority test.
  # Complete its balanced 3x evidence without repeating those expensive runs:
  # existing counts CPU/original/final = 1/2/1; this adds 2/1/2.
  exec "$py" tools/bench.py \
    --python "$py" \
    --runner "$root/tools/run_guarded_model.py" \
    --configs \
      "$cuda_final" "$cpu_original" "$cuda_original" \
      "$cuda_final" "$cpu_original" \
    --names \
      cuda-final-exact-r2 cpu-original-r2 cuda-original-r3 \
      cuda-final-exact-r3 cpu-original-r3 \
    --reps 1 --order fixed \
    --prompt 'The capital of France is' \
    --tokens 17 --warmup-steps 2 --timeout 3600 \
    --expect-token-ids '[17374,13,646,606,142957,37092,387,7081,306,17374,13,646,14715,91527,16575,387,1280]' \
    --expect-text ' Paris. The Eiffel Tower is located in Paris. The Louvre Museum is also' \
    --output-dir "$out"
fi

exec "$py" tools/bench.py \
  --python "$py" \
  --runner "$root/tools/run_guarded_model.py" \
  --configs "$cpu_original" "$cuda_original" "$cuda_final" \
  --names cpu-original cuda-original cuda-final-exact \
  --reps 3 --order rotate \
  --prompt 'The capital of France is' \
  --tokens 17 --warmup-steps 2 --timeout 3600 \
  --expect-token-ids '[17374,13,646,606,142957,37092,387,7081,306,17374,13,646,14715,91527,16575,387,1280]' \
  --expect-text ' Paris. The Eiffel Tower is located in Paris. The Louvre Museum is also' \
  --output-dir "$out"
