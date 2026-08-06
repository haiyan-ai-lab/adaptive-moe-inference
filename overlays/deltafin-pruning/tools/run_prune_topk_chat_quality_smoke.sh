#!/usr/bin/env bash
# One short, semantic-quality smoke for runtime-only Top-K pruning.
#
# This is approximate opt-in evidence.  It never deletes or rewrites an expert
# and deliberately does not enable the exact full-MoE assertion.  Use a user
# systemd transient/service with MemoryMax=96G and MemorySwapMax=0.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
top_k=${1:?usage: $0 TOP_K [OUTPUT_DIR]}
out=${2:-"$root/bench-results/prune-topk-chat-k${top_k}-$(date -u +%Y%m%dT%H%M%SZ)"}
venv=python3
# Ten-word target leaves tokenizer slack below the hard 20-token ceiling.
# This prevents an otherwise-correct answer from becoming an invalid truncated
# quality sample at low Top-K.
quality_prompt=${K3_QUALITY_PROMPT:-'Answer in ten words or fewer: How do randomized controlled trials reduce confounding?'}
prune_mode=${K3_PRUNE_MODE_OVERRIDE:-topk}
adaptive_min_k=${K3_ADAPTIVE_MIN_K:-2}
adaptive_mass=${K3_ADAPTIVE_MASS:-0.90}
trace_mode=${K3_TRACE_OVERRIDE:-off}
max_new=${K3_PRUNE_MAX_NEW:-20}

case "$top_k" in
  1|2|3|4|5|6|7|8|9|10|11|12|13|14|15|16) ;;
  *) echo "TOP_K must be in [1,16]: $top_k" >&2; exit 2 ;;
esac
case "$prune_mode" in
  topk|adaptive) ;;
  *) echo "K3_PRUNE_MODE_OVERRIDE must be topk or adaptive: $prune_mode" >&2; exit 2 ;;
esac
case "$trace_mode" in
  off|buffered|sync) ;;
  *) echo "K3_TRACE_OVERRIDE must be off, buffered, or sync: $trace_mode" >&2; exit 2 ;;
esac
if ! [[ "$max_new" =~ ^[0-9]+$ ]] || (( max_new < 6 || max_new > 20 )); then
  echo 'K3_PRUNE_MAX_NEW must be an integer in [6,20]' >&2
  exit 2
fi
if [[ "$prune_mode" == adaptive && "$top_k" != 16 ]]; then
  echo 'adaptive routing retains original Top-16 candidate set; TOP_K must be 16' >&2
  exit 2
fi
mkdir -p "$out"

if pgrep -af "${DELTAFIN_PROTECTED_PROCESS_PATTERN:-a^}" >/dev/null; then
  echo 'protected MusicGen process present; refusing K3 prune quality smoke' >&2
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

# Keep all non-MoE numerical choices fixed.  Adaptive mode deliberately keeps
# model config Top-16 and changes only router-selected subset at runtime.
if [[ "$prune_mode" == adaptive ]]; then
  prune_env="K3_PRUNE_MODE=adaptive K3_MOE_TOP_K=16 K3_ADAPTIVE_MIN_K=$adaptive_min_k K3_ADAPTIVE_MASS=$adaptive_mass"
else
  prune_env="K3_PRUNE_MODE=topk K3_MOE_TOP_K=$top_k"
fi
env_spec="$prune_env K3_DEV=cuda K3_SPINE=int8 K3_DTYPE=fp32 K3_APPROX=0 K3_REQUIRE_RUNTIME_IO=1 K3_REQUIRE_MIN_MEM_AVAILABLE_GIB=48 K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH=1 K3_FAST_MOE=1 K3_FETCH=v2 K3_EXPERT_READ=pread K3_PREAD_NOCACHE=0 K3_PREAD_WORKERS=8 K3_PREAD_MAX_FREE=40 K3_PREAD_DEPTH=2 K3_PRELOAD=1 K3_PREFETCH=1 K3_EXPERT_PREFETCH=0 K3_PILOT=0 K3_SPEC=0 K3_SPEC_AUDIT=1 K3_UAG_DRAFT=off K3_TEMPLATES=1 K3_TRACE=$trace_mode K3_TRACE_PATH=$out/router_trace.jsonl K3_PROFILE=0 K3_INT8_KDA_QKV=0 K3_MLA_QUERY_ALIAS=0 K3_CUDA_INT8_DEQUANT=on K3_MOE=cuda K3_CUDA_EXPERT_CACHE_LAYERS=92 K3_CUDA_EXPERT_CACHE_RESERVE=2GiB K3_CUDA_EXPERT_CACHE=0 K3_CUDA_CACHE_TRIM=1 K3_CUDA_T1_FAST=1 K3_CUDA_T1_RECORD_ONCE=0 K3_CUDA_T1_SCRATCH=0 K3_CUDA_DIRECT_PREAD=0 K3_CUDA_UPLOAD_PROFILE=0 K3_CUDA_GROUP_SIZE=4 K3_PREAD_RING=0 K3_COMPILE=0 K3_SHORTCONV=auto K3_SHORTCONV_AUTO_MAX_T=1 K3_INT8_LM_HEAD=1 K3_NATIVE_INT8=on K3_INT8_LM_HEAD_MAX_T=1 K3_CUDA_INT8_GEMV_WARPS=1 K3_SPINE_STREAM_NOCACHE=1 K3_SPINE_RESIDENT_GB=0 K3_REQUIRE_SPINE_RESIDENT_LAYERS=0 K3_REQUIRE_SPINE_RESIDENT_BYTES=0 K3_SPINE_PRELOAD_DEPTH=2 K3_CUDA_STAGE_SLOTS=1 K3_CUDA_UPLOAD_STREAM=0"

printf '%s\n' "$quality_prompt" >"$out/prompt.txt"
printf 'approximate_mode=%s\ntop_k=%s\nadaptive_min_k=%s\nadaptive_mass=%s\ntrace_mode=%s\nchat_template=1\nmax_new=%s\n' "$prune_mode" "$top_k" "$adaptive_min_k" "$adaptive_mass" "$trace_mode" "$max_new" >"$out/contract.txt"
cd "$root"
set +e
env $env_spec "$venv" tools/run_guarded_model.py \
  --prompt "$quality_prompt" --max-new "$max_new" --chat --chat-no-thinking \
  --events-jsonl "$out/events.jsonl" >"$out/stdout.log" 2>"$out/stderr.log"
status=$?
set -e
printf 'approximate Top-K candidate only: %s\n' "$out"
printf 'Manual/rule semantic acceptance required; raw continuation never qualifies.\n'
exit "$status"
