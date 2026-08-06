#!/usr/bin/env bash
# One short, approximate structural-pruning discovery run.
#
# Caller must place this script in a user systemd transient with the matching
# K3_MEMORY_MAX_GIB=96|100 MemoryMax and MemorySwapMax=0. It neither deletes
# nor rewrites experts. A discovery result is never a recommendation; only
# promotion into quality gates earns that status.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
active_layers=${1:?usage: $0 ACTIVE_LAYERS MOE_BYPASS_LAYERS SHARED_EXPERTS [OUTPUT_DIR]}
moe_bypass=${2:?usage: $0 ACTIVE_LAYERS MOE_BYPASS_LAYERS SHARED_EXPERTS [OUTPUT_DIR]}
shared_kept=${3:?usage: $0 ACTIVE_LAYERS MOE_BYPASS_LAYERS SHARED_EXPERTS [OUTPUT_DIR]}
out=${4:-"$root/bench-results/prune-structural-discovery-a${active_layers}-m${moe_bypass}-s${shared_kept}-$(date -u +%Y%m%dT%H%M%SZ)"}
venv=${DELTAFIN_PYTHON:-python3}
prompt=${K3_DISCOVERY_PROMPT:-'用不超过20个中文字符回答：什么是双因素认证？'}
max_new=${K3_DISCOVERY_MAX_NEW:-8}
baseline=${K3_DISCOVERY_BASELINE:-0}
quality_gate=${K3_QUALITY_GATE:-0}
quality_early_stop=${K3_QUALITY_EARLY_STOP:-$quality_gate}
prefill_discovery=${K3_PREFILL_DISCOVERY:-0}
long_decode_discovery=${K3_LONG_DECODE_DISCOVERY:-0}
layer_mask=${K3_PRUNE_LAYER_MASK:-}
calibrate=${K3_PRUNE_CALIBRATE:-0}
combo_top_k=${K3_PRUNE_COMBO_TOP_K:-16}
layer_aware_default=${K3_PRUNE_NONCRITICAL_TOP_K:-}
layer_aware_critical=${K3_PRUNE_CRITICAL_TOPK_LAYERS:-}
layer_io_telemetry=${K3_LAYER_IO_TELEMETRY:-0}
shared_resident_gib=${K3_SHARED_RESIDENT_GB:-0}
require_shared_resident_bytes=${K3_REQUIRE_SHARED_RESIDENT_BYTES:-0}
pread_nocache=${K3_PREAD_NOCACHE:-0}
memory_max_gib=${K3_MEMORY_MAX_GIB:-96}

if [[ "$quality_gate" == 1 && -z "${K3_DISCOVERY_MAX_NEW+x}" ]]; then
  max_new=50
fi

if ! [[ "$active_layers" =~ ^[0-9]+$ ]] || (( active_layers < 16 || active_layers > 93 )); then
  echo 'ACTIVE_LAYERS must be an integer in [16,93]' >&2
  exit 2
fi
case "$moe_bypass" in 0|4|8|12|16|23) ;; *) echo 'MOE_BYPASS_LAYERS must be 0, 4, 8, 12, 16, or 23' >&2; exit 2 ;; esac
case "$shared_kept" in 0|1|2) ;; *) echo 'SHARED_EXPERTS must be 0, 1, or 2' >&2; exit 2 ;; esac
if ! [[ "$combo_top_k" =~ ^[0-9]+$ ]] || (( combo_top_k < 1 || combo_top_k > 16 )); then
  echo 'K3_PRUNE_COMBO_TOP_K must be an integer in [1,16]' >&2
  exit 2
fi
if [[ -n "$layer_aware_default$layer_aware_critical" ]]; then
  if [[ "$combo_top_k" != 16 ]] || [[ -z "$layer_aware_default" || -z "$layer_aware_critical" ]]; then
    echo 'layer-aware Top-K requires K3_PRUNE_COMBO_TOP_K=16 plus default and critical-layer settings' >&2
    exit 2
  fi
fi
case "$calibrate" in 0|1) ;; *) echo 'K3_PRUNE_CALIBRATE must be 0 or 1' >&2; exit 2 ;; esac
case "$prefill_discovery" in 0|1) ;; *) echo 'K3_PREFILL_DISCOVERY must be 0 or 1' >&2; exit 2 ;; esac
case "$long_decode_discovery" in 0|1) ;; *) echo 'K3_LONG_DECODE_DISCOVERY must be 0 or 1' >&2; exit 2 ;; esac
case "$quality_early_stop" in 0|1) ;; *) echo 'K3_QUALITY_EARLY_STOP must be 0 or 1' >&2; exit 2 ;; esac
case "$layer_io_telemetry" in 0|1) ;; *) echo 'K3_LAYER_IO_TELEMETRY must be 0 or 1' >&2; exit 2 ;; esac
case "$pread_nocache" in 0|1) ;; *) echo 'K3_PREAD_NOCACHE must be 0 or 1' >&2; exit 2 ;; esac
case "$memory_max_gib" in 96|100) ;; *) echo 'K3_MEMORY_MAX_GIB must be 96 or 100' >&2; exit 2 ;; esac
if ! [[ "$shared_resident_gib" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
  echo 'K3_SHARED_RESIDENT_GB must be a non-negative number' >&2
  exit 2
fi
if ! [[ "$require_shared_resident_bytes" =~ ^[0-9]+$ ]]; then
  echo 'K3_REQUIRE_SHARED_RESIDENT_BYTES must be a non-negative integer' >&2
  exit 2
fi
if [[ "$prefill_discovery" == 1 && "$long_decode_discovery" == 1 ]]; then
  echo 'prefill and long-decode discovery modes are mutually exclusive' >&2
  exit 2
elif [[ "$prefill_discovery" == 1 ]]; then
  if [[ "$quality_gate" != 0 || "$max_new" != 1 ]]; then
    echo 'prefill discovery requires K3_QUALITY_GATE=0 and K3_DISCOVERY_MAX_NEW=1' >&2
    exit 2
  fi
elif [[ "$quality_gate" == 1 ]]; then
  # One longest pass only. Inspect streamed output at token 8/16/32/50 and
  # stop when rubric is met; architecture comparisons may also capture token 64.
  case "$max_new" in
    50|64) ;;
    *) echo 'K3_DISCOVERY_MAX_NEW must be 50 or 64 for a quality gate; use one longest pass' >&2; exit 2 ;;
  esac
elif [[ "$long_decode_discovery" == 1 ]]; then
  if [[ "$quality_gate" != 0 || "$max_new" != 32 ]]; then
    echo 'long-decode discovery requires K3_QUALITY_GATE=0 and K3_DISCOVERY_MAX_NEW=32' >&2
    exit 2
  fi
else
  case "$max_new" in 6|7|8|9|10) ;; *) echo 'K3_DISCOVERY_MAX_NEW must be in [6,10]' >&2; exit 2 ;; esac
fi
if [[ "$active_layers" == 93 && "$moe_bypass" == 0 && "$shared_kept" == 2 && "$baseline" != 1 && "$calibrate" != 1 ]]; then
  echo 'discovery candidate must change at least one structural control' >&2
  exit 2
fi
if [[ "$baseline" == 1 && ( "$active_layers" != 93 || "$moe_bypass" != 0 || "$shared_kept" != 2 ) ]]; then
  echo 'K3_DISCOVERY_BASELINE=1 requires 93 physical layers, no MoE bypass, and 2 shared experts' >&2
  exit 2
fi
if [[ -z "${INVOCATION_ID:-}" ]]; then
  echo 'refusing direct full-model run; invoke from user systemd transient' >&2
  exit 64
fi
# Enforce limit rather than trusting transient unit name.  Existing system
# swap occupancy is permitted; this cgroup may not allocate any more.
cgroup_rel=$(awk -F: '$1 == "0" {print $3; exit}' /proc/self/cgroup)
memory_max_path="/sys/fs/cgroup${cgroup_rel}/memory.max"
swap_max_path="/sys/fs/cgroup${cgroup_rel}/memory.swap.max"
expected_memory_max=$((memory_max_gib * 1024 * 1024 * 1024))
if [[ -z "$cgroup_rel" || ! -r "$memory_max_path" || ! -r "$swap_max_path" ]]; then
  echo 'cannot verify cgroup v2 memory limits' >&2
  exit 64
fi
if [[ "$(<"$memory_max_path")" != "$expected_memory_max" ]]; then
  echo "refusing without cgroup MemoryMax=${memory_max_gib}G: $memory_max_path" >&2
  exit 64
fi
if [[ "$(<"$swap_max_path")" != 0 ]]; then
  echo "refusing without cgroup MemorySwapMax=0: $swap_max_path" >&2
  exit 64
fi
if pgrep -af "${DELTAFIN_PROTECTED_PROCESS_PATTERN:-a^}" >/dev/null; then
  echo 'protected MusicGen process present; refusing structural discovery' >&2
  exit 75
fi
if pgrep -af '[k]imi_run.py' >/dev/null; then
  echo 'Kimi process already present; refusing concurrent structural discovery' >&2
  exit 75
fi
available_kib=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)
if (( available_kib < 64 * 1024 * 1024 )); then
  echo "MemAvailable below 64 GiB: ${available_kib} KiB" >&2
  exit 75
fi

mkdir -p "$out"
printf '%s\n' "$prompt" >"$out/prompt.txt"
if [[ "$baseline" == 1 ]]; then
  printf 'stage=%s\nmode=exact-baseline\nphysical_decoder_layers=93\nactive_layers=93\nmoe_bypass_layers=0\nshared_experts_kept=2\nmax_new=%s\nchat_template=1\n' \
    "$quality_gate" "$max_new" >"$out/contract.txt"
  prune_spec=""
  analyzer_args=(--top-k 16)
else
  prune_mode=structural
  if [[ -n "$layer_aware_default" ]]; then
    prune_mode=structural_layer_topk
  elif (( combo_top_k != 16 )); then
    prune_mode=structural_topk
  fi
  stage=discovery
  if [[ "$prefill_discovery" == 1 ]]; then stage=prefill-discovery; fi
  if [[ "$long_decode_discovery" == 1 ]]; then stage=long-decode-discovery; fi
  printf 'stage=%s\nmode=%s\nactive_layers=%s\nmoe_bypass_layers=%s\nshared_experts_kept=%s\nmoe_top_k=%s\nlayer_aware_default_k=%s\nlayer_aware_critical_layers=%s\nmax_new=%s\nquality_longest_pass=%s\nquality_early_stop=%s\nlayer_io_telemetry=%s\nshared_resident_gib=%s\nrequire_shared_resident_bytes=%s\npread_nocache=%s\nchat_template=1\n' \
    "$stage" "$prune_mode" "$active_layers" "$moe_bypass" "$shared_kept" "$combo_top_k" "$layer_aware_default" "$layer_aware_critical" "$max_new" "$quality_gate" "$quality_early_stop" "$layer_io_telemetry" "$shared_resident_gib" "$require_shared_resident_bytes" "$pread_nocache" >"$out/contract.txt"
  prune_spec="K3_PRUNE_MODE=$prune_mode K3_PRUNE_ACTIVE_LAYERS=$active_layers K3_PRUNE_MOE_BYPASS_LAYERS=$moe_bypass K3_PRUNE_SHARED_EXPERTS=$shared_kept K3_PRUNE_LAYER_MASK=$layer_mask K3_PRUNE_CALIBRATE=$calibrate K3_PRUNE_NONCRITICAL_TOP_K=$layer_aware_default K3_PRUNE_CRITICAL_TOPK_LAYERS=$layer_aware_critical"
  analyzer_args=(--top-k "$combo_top_k" --structural)
  if [[ -n "$layer_aware_default" ]]; then analyzer_args+=(--layer-aware); fi
  if [[ "$quality_early_stop" == 1 ]]; then analyzer_args+=(--allow-quality-early-stop); fi
fi

env_spec="$prune_spec K3_MEMORY_MAX_GIB=$memory_max_gib K3_MOE_TOP_K=$combo_top_k K3_DEV=cuda K3_SPINE=int8 K3_DTYPE=fp32 K3_APPROX=0 K3_REQUIRE_RUNTIME_IO=1 K3_REQUIRE_MIN_MEM_AVAILABLE_GIB=48 K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH=1 K3_FAST_MOE=1 K3_FETCH=v2 K3_EXPERT_READ=pread K3_PREAD_NOCACHE=$pread_nocache K3_PREAD_WORKERS=8 K3_PREAD_MAX_FREE=40 K3_PREAD_DEPTH=2 K3_PRELOAD=1 K3_PREFETCH=1 K3_EXPERT_PREFETCH=0 K3_PILOT=0 K3_SPEC=0 K3_SPEC_AUDIT=1 K3_UAG_DRAFT=off K3_TEMPLATES=1 K3_TRACE=off K3_PROFILE=0 K3_INT8_KDA_QKV=0 K3_MLA_QUERY_ALIAS=0 K3_CUDA_INT8_DEQUANT=on K3_MOE=cuda K3_CUDA_EXPERT_CACHE_LAYERS=92 K3_CUDA_EXPERT_CACHE_RESERVE=2GiB K3_CUDA_EXPERT_CACHE=0 K3_CUDA_CACHE_TRIM=1 K3_CUDA_T1_FAST=1 K3_CUDA_T1_RECORD_ONCE=0 K3_CUDA_T1_SCRATCH=0 K3_CUDA_DIRECT_PREAD=0 K3_CUDA_UPLOAD_PROFILE=0 K3_CUDA_GROUP_SIZE=4 K3_PREAD_RING=0 K3_COMPILE=0 K3_SHORTCONV=auto K3_SHORTCONV_AUTO_MAX_T=1 K3_INT8_LM_HEAD=1 K3_NATIVE_INT8=on K3_INT8_LM_HEAD_MAX_T=1 K3_CUDA_INT8_GEMV_WARPS=1 K3_SPINE_STREAM_NOCACHE=1 K3_SPINE_RESIDENT_GB=0 K3_REQUIRE_SPINE_RESIDENT_LAYERS=0 K3_REQUIRE_SPINE_RESIDENT_BYTES=0 K3_SPINE_PRELOAD_DEPTH=2 K3_CUDA_STAGE_SLOTS=1 K3_CUDA_UPLOAD_STREAM=0 K3_LAYER_IO_TELEMETRY=$layer_io_telemetry K3_SHARED_RESIDENT_GB=$shared_resident_gib K3_REQUIRE_SHARED_RESIDENT_BYTES=$require_shared_resident_bytes"

cd "$root"
status=1
set +e
env $env_spec "$venv" tools/run_guarded_model.py \
  --prompt "$prompt" --max-new "$max_new" --chat --chat-no-thinking \
  --events-jsonl "$out/events.jsonl" >"$out/stdout.log" 2>"$out/stderr.log"
status=$?
set -e
if (( status == 0 )); then
  "$venv" tools/analyze_prune_topk_run.py "$out/events.jsonl" \
    "${analyzer_args[@]}" --output "$out/summary.json" >"$out/analyze.stdout" 2>&1 || status=$?
fi
printf 'structural discovery or exact baseline: %s\n' "$out"
exit "$status"
