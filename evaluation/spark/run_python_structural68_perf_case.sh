#!/usr/bin/env bash
# Run one mature Python structural68 row-INT8 P0/P1 performance case.
# Invoke only from a user systemd transient with MemoryMax=100G and
# MemorySwapMax=0.  Chat thinking remains enabled so the input template is
# identical to the native runtime's default K3 chat contract.
set -euo pipefail
umask 077

question_id=${1:?usage: $0 QUESTION_ID MAX_NEW PROMPT_FILE OUTPUT_DIR [P0|P1]}
max_new=${2:?usage: $0 QUESTION_ID MAX_NEW PROMPT_FILE OUTPUT_DIR [P0|P1]}
prompt_file=${3:?usage: $0 QUESTION_ID MAX_NEW PROMPT_FILE OUTPUT_DIR [P0|P1]}
out=${4:?usage: $0 QUESTION_ID MAX_NEW PROMPT_FILE OUTPUT_DIR [P0|P1]}
arm=${5:-P0}
value_audit=${K3_DSPARK_VALUE_AUDIT:-0}
spec_audit=${K3_SPEC_AUDIT:-0}

root=${DELTAFIN_ROOT:?DELTAFIN_ROOT must point at the mature Deltafin pruning worktree}
python_bin=${DELTAFIN_PYTHON:?DELTAFIN_PYTHON must point at the mature runtime Python}
memory_max_gib=100
mask='0,1,2,3,4,5,6,7,8,9,10,11,12,17,18,19,20,21,22,23,24,33,34,35,36,44,45,46,47,48,53,54,55,56,57,58,59,60,62,63,64,65,66,67,68,69,70,71,72,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92'

# ShortConv and verifier width are assembled exactly once so an explicit
# override reaches the run.  Previously env_spec pinned both after $draft_env
# was interpolated, so anything passed in was silently discarded.
shortconv=${K3_SHORTCONV:-auto}
shortconv_auto_max_t=${K3_SHORTCONV_AUTO_MAX_T:-1}
probe_drafts=${K3_UAG_PROBE_DRAFTS:-2}
max_drafts=${K3_UAG_MAX_DRAFTS:-7}
row_exact_t=${K3_ROW_EXACT_T:-1}
# Fails the run when anything on the machine swaps.  Correct for publishing an
# absolute number; too strict for a paired A/B, where a desktop session touching
# swap hits both arms and the alternating order balances it.  Default stays 1.
require_no_swap_growth=${K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH:-1}
kda_recurrent_t=${K3_KDA_RECURRENT_T:-1}
replay_oracle=${K3_DSPARK_REPLAY_ORACLE:-0}
trace_layer=${K3_DSPARK_TRACE_LAYER:-}
skip_first=${K3_DSPARK_SKIP_FIRST_STEPS:-0}

if ! [[ "$question_id" =~ ^[a-z0-9][a-z0-9-]*$ ]]; then
  echo 'QUESTION_ID is invalid' >&2
  exit 2
fi
if ! [[ "$max_new" =~ ^[0-9]+$ ]] || (( max_new < 4 || max_new > 64 )); then
  echo 'MAX_NEW must be an integer in [4,64]' >&2
  exit 2
fi
[[ "$arm" == P0 || "$arm" == P1 ]] \
  || { echo 'ARM must be P0 or P1' >&2; exit 2; }
[[ "$value_audit" == 0 || "$value_audit" == 1 ]] \
  || { echo 'K3_DSPARK_VALUE_AUDIT must be 0 or 1' >&2; exit 2; }
[[ "$spec_audit" == 0 || "$spec_audit" == 1 ]] \
  || { echo 'K3_SPEC_AUDIT must be 0 or 1' >&2; exit 2; }
[[ "$row_exact_t" == 0 || "$row_exact_t" == 1 ]] \
  || { echo 'K3_ROW_EXACT_T must be 0 or 1' >&2; exit 2; }
[[ "$kda_recurrent_t" == 0 || "$kda_recurrent_t" == 1 ]] \
  || { echo 'K3_KDA_RECURRENT_T must be 0 or 1' >&2; exit 2; }
[[ "$require_no_swap_growth" == 0 || "$require_no_swap_growth" == 1 ]] \
  || { echo 'K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH must be 0 or 1' >&2; exit 2; }
[[ "$shortconv" == auto || "$shortconv" == mulsum || "$shortconv" == conv1d ]] \
  || { echo 'K3_SHORTCONV must be auto, mulsum, or conv1d' >&2; exit 2; }
[[ "$shortconv_auto_max_t" =~ ^[0-9]+$ ]] && (( shortconv_auto_max_t >= 1 )) \
  || { echo 'K3_SHORTCONV_AUTO_MAX_T must be a positive integer' >&2; exit 2; }
[[ "$probe_drafts" =~ ^[0-9]+$ ]] && (( probe_drafts >= 1 )) \
  || { echo 'K3_UAG_PROBE_DRAFTS must be a positive integer' >&2; exit 2; }
[[ "$max_drafts" =~ ^[0-9]+$ ]] && (( max_drafts >= 1 && max_drafts <= 7 )) \
  || { echo 'K3_UAG_MAX_DRAFTS must be an integer in [1,7]' >&2; exit 2; }
(( probe_drafts <= max_drafts )) \
  || { echo 'K3_UAG_PROBE_DRAFTS must not exceed K3_UAG_MAX_DRAFTS' >&2; exit 2; }
if [[ "$value_audit" == 1 && "$arm" != P1 ]]; then
  echo 'K3_DSPARK_VALUE_AUDIT requires P1' >&2
  exit 2
fi
[[ -d "$root" && ! -L "$root" ]] || { echo 'DELTAFIN_ROOT must be a real directory' >&2; exit 2; }
[[ -x "$python_bin" ]] || { echo 'DELTAFIN_PYTHON is not executable' >&2; exit 2; }
[[ -f "$prompt_file" && ! -L "$prompt_file" ]] || { echo 'PROMPT_FILE must be a real file' >&2; exit 2; }
[[ ! -e "$out" ]] || { echo 'OUTPUT_DIR already exists' >&2; exit 2; }

if [[ -z "${INVOCATION_ID:-}" ]]; then
  echo 'refusing direct full-model run; invoke from user systemd transient' >&2
  exit 64
fi
cgroup_rel=$(awk -F: '$1 == "0" {print $3; exit}' /proc/self/cgroup)
memory_max_path="/sys/fs/cgroup${cgroup_rel}/memory.max"
swap_max_path="/sys/fs/cgroup${cgroup_rel}/memory.swap.max"
expected_memory_max=$((memory_max_gib * 1024 * 1024 * 1024))
[[ -n "$cgroup_rel" && -r "$memory_max_path" && -r "$swap_max_path" ]] \
  || { echo 'cannot verify cgroup v2 memory limits' >&2; exit 64; }
[[ "$(<"$memory_max_path")" == "$expected_memory_max" ]] \
  || { echo 'refusing without cgroup MemoryMax=100G' >&2; exit 64; }
[[ "$(<"$swap_max_path")" == 0 ]] \
  || { echo 'refusing without cgroup MemorySwapMax=0' >&2; exit 64; }
if pgrep -af "${DELTAFIN_PROTECTED_PROCESS_PATTERN:?DELTAFIN_PROTECTED_PROCESS_PATTERN is required}" >/dev/null; then
  echo 'protected process present; refusing performance run' >&2
  exit 75
fi
if pgrep -af '[k]imi_run.py|[f]ixed_batch_decode.py|[d]eltafin benchmark' >/dev/null; then
  echo 'another K3 workload is present; refusing concurrent performance run' >&2
  exit 75
fi
available_kib=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)
if (( available_kib < 100 * 1024 * 1024 )); then
  echo 'MemAvailable below 100 GiB' >&2
  exit 75
fi

prompt=$(<"$prompt_file")
[[ -n "${prompt//[[:space:]]/}" ]] || { echo 'prompt is empty' >&2; exit 2; }
if [[ "$arm" == P1 ]]; then
  dspark_bridge=${K3_DSPARK_BRIDGE:?K3_DSPARK_BRIDGE is required for P1}
  dspark_root=${K3_DSPARK_ROOT:?K3_DSPARK_ROOT is required for P1}
  dspark_target_commit=${K3_DSPARK_TARGET_COMMIT:-row-exact-T}
  case "$dspark_target_commit" in
    sequential|replay|row-exact-T) ;;
    *) echo 'K3_DSPARK_TARGET_COMMIT must be sequential, replay or row-exact-T' >&2
       exit 64 ;;
  esac
  if [[ "$value_audit" == 1 \
        && "$dspark_target_commit" != sequential \
        && "$dspark_target_commit" != row-exact-T ]]; then
    echo 'K3_DSPARK_VALUE_AUDIT requires sequential or row-exact-T' >&2
    exit 64
  fi
  [[ -f "$dspark_bridge" && ! -L "$dspark_bridge" ]] \
    || { echo 'K3_DSPARK_BRIDGE must be a real file' >&2; exit 2; }
  [[ -d "$dspark_root" && ! -L "$dspark_root" ]] \
    || { echo 'K3_DSPARK_ROOT must be a real directory' >&2; exit 2; }
  draft_contract="dspark=native-dspark\nspeculative=1\nprobe_drafts=$probe_drafts\nmax_drafts=$max_drafts\nverifier_width_max=$((max_drafts + 1))\nexactness=relative-to-structural68\nspec_audit=$spec_audit\nvalue_audit=$value_audit\nrow_exact_t=$row_exact_t\nkda_recurrent_t=$kda_recurrent_t\nreplay_oracle=$replay_oracle\n"
  draft_env="K3_SPEC=1 K3_SPEC_DEPTH=1 K3_SPEC_ROLLBACK=replay K3_SPEC_AUDIT=$spec_audit K3_UAG_DRAFT=native-dspark K3_UAG_PROBE_DRAFTS=$probe_drafts K3_UAG_MAX_DRAFTS=$max_drafts K3_DSPARK_TARGET_COMMIT=$dspark_target_commit K3_DSPARK_VALUE_AUDIT=$value_audit K3_DSPARK_BRIDGE=$dspark_bridge K3_DSPARK_ROOT=$dspark_root K3_DSPARK_MAX_CONTEXT=8192 K3_ROW_EXACT_T=$row_exact_t K3_KDA_RECURRENT_T=$kda_recurrent_t K3_DSPARK_REPLAY_ORACLE=$replay_oracle K3_DSPARK_TRACE_LAYER=$trace_layer K3_DSPARK_SKIP_FIRST_STEPS=$skip_first"
else
  draft_contract="dspark=off\nspeculative=0\nexactness=target-only-structural68\nspec_audit=$spec_audit\n"
  draft_env="K3_SPEC=0 K3_SPEC_AUDIT=$spec_audit K3_UAG_DRAFT=off"
fi
mkdir -m 700 -- "$out"
printf '%s\n' "$prompt" >"$out/prompt.txt"
stage=python-structural68-dspark-performance
[[ "$value_audit" == 1 ]] && stage=python-structural68-dspark-value-audit
printf 'stage=%s\narm=%s\nquestion_id=%s\nprofile=structural68\nactive_layers=68\nskipped_layers=25\nmoe_top_k=16\nspine=int8\nmax_new=%s\nmemory_max_gib=100\nchat_template=1\nchat_thinking=1\nshortconv=%s\nshortconv_auto_max_t=%s\nrequire_no_swap_growth=%s\n%b' \
  "$stage" "$arm" "$question_id" "$max_new" "$shortconv" "$shortconv_auto_max_t" \
  "$require_no_swap_growth" "$draft_contract" >"$out/contract.txt"

env_spec="K3_PRUNE_MODE=structural K3_PRUNE_ACTIVE_LAYERS=68 K3_PRUNE_MOE_BYPASS_LAYERS=0 K3_PRUNE_SHARED_EXPERTS=2 K3_PRUNE_LAYER_MASK=$mask K3_PRUNE_CALIBRATE=0 K3_PRUNE_NONCRITICAL_TOP_K= K3_PRUNE_CRITICAL_TOPK_LAYERS= K3_MOE_TOP_K=16 K3_DEV=cuda K3_SPINE=int8 K3_DTYPE=fp32 K3_APPROX=0 K3_REQUIRE_RUNTIME_IO=1 K3_REQUIRE_MIN_MEM_AVAILABLE_GIB=48 K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH=$require_no_swap_growth K3_FAST_MOE=1 K3_FETCH=v2 K3_EXPERT_READ=pread K3_PREAD_NOCACHE=0 K3_PREAD_WORKERS=8 K3_PREAD_MAX_FREE=40 K3_PREAD_DEPTH=2 K3_PRELOAD=1 K3_PREFETCH=1 K3_EXPERT_PREFETCH=0 K3_PILOT=0 $draft_env K3_TEMPLATES=1 K3_TRACE=off K3_PROFILE=0 K3_INT8_KDA_QKV=0 K3_MLA_QUERY_ALIAS=0 K3_CUDA_INT8_DEQUANT=on K3_MOE=cuda K3_CUDA_EXPERT_CACHE_LAYERS=92 K3_CUDA_EXPERT_CACHE_RESERVE=2GiB K3_CUDA_EXPERT_CACHE=0 K3_CUDA_CACHE_TRIM=1 K3_CUDA_T1_FAST=1 K3_CUDA_T1_RECORD_ONCE=0 K3_CUDA_T1_SCRATCH=0 K3_CUDA_DIRECT_PREAD=0 K3_CUDA_UPLOAD_PROFILE=0 K3_CUDA_GROUP_SIZE=4 K3_PREAD_RING=0 K3_COMPILE=0 K3_SHORTCONV=$shortconv K3_SHORTCONV_AUTO_MAX_T=$shortconv_auto_max_t K3_INT8_LM_HEAD=1 K3_NATIVE_INT8=on K3_INT8_LM_HEAD_MAX_T=1 K3_CUDA_INT8_GEMV_WARPS=1 K3_SPINE_STREAM_NOCACHE=1 K3_SPINE_RESIDENT_GB=0 K3_REQUIRE_SPINE_RESIDENT_LAYERS=0 K3_REQUIRE_SPINE_RESIDENT_BYTES=0 K3_SPINE_PRELOAD_DEPTH=2 K3_CUDA_STAGE_SLOTS=1 K3_CUDA_UPLOAD_STREAM=0 K3_LAYER_IO_TELEMETRY=0 K3_SHARED_RESIDENT_GB=0 K3_REQUIRE_SHARED_RESIDENT_BYTES=0 K3_MEMORY_MAX_GIB=100"

cd "$root"
awk '/SwapFree:/ {print $2}' /proc/meminfo >"$out/swapfree-before-kb.txt"
status=1
set +e
env $env_spec "$python_bin" tools/run_guarded_model.py \
  --prompt "$prompt" --max-new "$max_new" --chat \
  --events-jsonl "$out/events.jsonl" >"$out/stdout.log" 2>"$out/stderr.log"
status=$?
set -e
awk '/SwapFree:/ {print $2}' /proc/meminfo >"$out/swapfree-after-kb.txt"
if (( status == 0 )); then
  # Prove the requested ShortConv path actually took effect.  The effective
  # mode lives in events.jsonl, not summary.json.  Requesting mulsum and
  # silently running conv1d at T>1 would invalidate the whole comparison.
  effective=$(jq -c 'select(.event == "run_start")
    | .config.spec_exactness_config.attention_shortconv_effective' \
    "$out/events.jsonl" 2>/dev/null | head -1)
  printf '%s\n' "$effective" >"$out/shortconv-effective.json"
  if [[ -z "$effective" || "$effective" == null ]]; then
    echo 'cannot read attention_shortconv_effective from events.jsonl' >&2
    status=65
  elif [[ "$shortconv" == mulsum ]]; then
    jq -e 'to_entries | all(.value == "mulsum")' <<<"$effective" >/dev/null \
      || { echo "requested mulsum but effective modes are $effective" >&2
           status=65; }
  fi
fi
if (( status == 0 )) && [[ "$arm" == P1 ]]; then
  # Assert the observed verifier width, not the requested one.  The width is
  # decode_step.speculation.actual_verify_t == len([pending, *drafts]), so the
  # contract cap is max_drafts + 1.
  observed=$(jq -s --argjson cap "$((max_drafts + 1))" '
    [ .[] | select(.event == "decode_step") | .speculation
      | if type == "array" then .[] else . end
      | .actual_verify_t // empty ] as $w
    | { n: ($w | length), min: ($w | min // 0), max: ($w | max // 0), cap: $cap }' \
    "$out/events.jsonl" 2>/dev/null)
  printf '%s\n' "$observed" >"$out/verifier-width.json"
  jq -e '.n > 0 and .min >= 1 and .max <= .cap' <<<"$observed" >/dev/null \
    || { echo "verifier width evidence failed its contract: $observed" >&2
         status=65; }
fi
if (( status == 0 )); then
  "$python_bin" tools/analyze_prune_topk_run.py "$out/events.jsonl" \
    --top-k 16 --structural --allow-quality-early-stop \
    --output "$out/summary.json" >"$out/analyze.stdout" 2>&1 || status=$?
fi
printf 'Python structural68 %s performance case %s: %s (status %s)\n' "$arm" "$question_id" "$out" "$status"
exit "$status"
