#!/usr/bin/env bash
# Collect one semantic-quality candidate oracle. This is intentionally a single
# guarded exact T1 child; a human/explicit rule must accept its chat answer
# before it becomes an oracle for any `bench.py` T1/T2 comparison. Do not use
# bench's first-run oracle mode here: packed LM-head exactness has independent
# KAT/full A/B evidence, while semantic collection has no prior token oracle.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
out=${1:-"$root/bench-results/cuda-chat-quality-research-rct-$(date -u +%Y%m%dT%H%M%SZ)"}
venv=python3
quality_prompt=${K3_QUALITY_PROMPT:-'Answer only, in one sentence of at most 20 words: How do randomized controlled trials reduce confounding?'}
mkdir "$out"

if pgrep -af "${DELTAFIN_PROTECTED_PROCESS_PATTERN:-a^}" >/dev/null; then
  echo 'protected MusicGen process present; refusing K3 quality smoke' >&2
  exit 75
fi
if pgrep -af '[k]imi_run.py' >/dev/null; then
  echo 'Kimi process already present; refusing concurrent K3 quality smoke' >&2
  exit 75
fi
available_kib=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)
if (( available_kib < 64 * 1024 * 1024 )); then
  echo "MemAvailable below 64 GiB: ${available_kib} KiB" >&2
  exit 75
fi

# No speculative path: authoritative sequential T1. Admission requires 64 GiB;
# runtime retains 48 GiB hard floor. Packed head reuses independently verified
# exact CUDA code to reclaim memory before this long chat-template prefill.
env_spec='K3_DEV=cuda K3_SPINE=int8 K3_DTYPE=fp32 K3_APPROX=0 K3_MOE_TOP_K=16 K3_REQUIRE_EXACT_FULL_MOE=1 K3_REQUIRE_RUNTIME_IO=1 K3_REQUIRE_MIN_MEM_AVAILABLE_GIB=48 K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH=1 K3_FAST_MOE=1 K3_FETCH=v2 K3_EXPERT_READ=pread K3_PREAD_NOCACHE=0 K3_PREAD_WORKERS=8 K3_PREAD_MAX_FREE=40 K3_PREAD_DEPTH=2 K3_PRELOAD=1 K3_PREFETCH=1 K3_EXPERT_PREFETCH=0 K3_PILOT=0 K3_SPEC=0 K3_SPEC_AUDIT=1 K3_UAG_DRAFT=off K3_TEMPLATES=1 K3_TRACE=off K3_PROFILE=0 K3_INT8_KDA_QKV=0 K3_MLA_QUERY_ALIAS=0 K3_CUDA_INT8_DEQUANT=on K3_MOE=cuda K3_CUDA_EXPERT_CACHE_LAYERS=92 K3_CUDA_EXPERT_CACHE_RESERVE=2GiB K3_CUDA_EXPERT_CACHE=0 K3_CUDA_CACHE_TRIM=1 K3_CUDA_T1_FAST=1 K3_CUDA_T1_RECORD_ONCE=0 K3_CUDA_T1_SCRATCH=0 K3_CUDA_DIRECT_PREAD=0 K3_CUDA_UPLOAD_PROFILE=0 K3_CUDA_GROUP_SIZE=4 K3_PREAD_RING=0 K3_COMPILE=0 K3_SHORTCONV=auto K3_SHORTCONV_AUTO_MAX_T=1 K3_INT8_LM_HEAD=1 K3_NATIVE_INT8=on K3_INT8_LM_HEAD_MAX_T=1 K3_CUDA_INT8_GEMV_WARPS=1 K3_SPINE_STREAM_NOCACHE=1 K3_SPINE_RESIDENT_GB=0 K3_REQUIRE_SPINE_RESIDENT_LAYERS=0 K3_REQUIRE_SPINE_RESIDENT_BYTES=0 K3_SPINE_PRELOAD_DEPTH=2 K3_CUDA_STAGE_SLOTS=1 K3_CUDA_UPLOAD_STREAM=0'

cd "$root"
set +e
env $env_spec "$venv" tools/run_guarded_model.py \
  --prompt "$quality_prompt" \
  --max-new 20 --chat --chat-no-thinking --events-jsonl "$out/events.jsonl" \
  >"$out/stdout.log" 2>"$out/stderr.log"
status=$?
set -e

printf 'candidate oracle only: %s\n' "$out"
printf 'Manual/rule semantic acceptance required before any comparison.\n'
exit "$status"
