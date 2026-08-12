#!/usr/bin/env bash
# Resumable 8/32/64-token paired comparison of mature Python structural68
# target-only (P0) and the same target with Native DSpark (P1).
set -euo pipefail
umask 077

die() { printf '%s\n' "$*" >&2; exit 64; }

[[ $# -eq 2 ]] || die 'usage: run_python_p0_p1_perf.sh PROMPT_FILE OUTPUT_DIR'
prompt_file=$1
output_dir=$2
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
runner="$here/run_python_structural68_perf_case.sh"

: "${DELTAFIN_ROOT:?DELTAFIN_ROOT is required}"
: "${DELTAFIN_PYTHON:?DELTAFIN_PYTHON is required}"
: "${K3_DSPARK_BRIDGE:?K3_DSPARK_BRIDGE is required}"
: "${K3_DSPARK_ROOT:?K3_DSPARK_ROOT is required}"
: "${DELTAFIN_PROTECTED_PROCESS_PATTERN:?DELTAFIN_PROTECTED_PROCESS_PATTERN is required}"
: "${DELTAFIN_PROTECTED_PROCESS_MARKERS:?DELTAFIN_PROTECTED_PROCESS_MARKERS is required}"

[[ -f "$prompt_file" && ! -L "$prompt_file" ]] || die 'PROMPT_FILE must be a real file'
[[ -x "$runner" && ! -L "$runner" ]] || die 'P0/P1 runner is unavailable'
[[ "$output_dir" == /* && ! -L "$output_dir" ]] || die 'OUTPUT_DIR must be an absolute non-symlink path'
[[ -f "$K3_DSPARK_BRIDGE" && ! -L "$K3_DSPARK_BRIDGE" ]] || die 'DSpark bridge is unavailable'
[[ -d "$K3_DSPARK_ROOT" && ! -L "$K3_DSPARK_ROOT" ]] || die 'DSpark checkpoint is unavailable'

# This is the publication-grade runner.  Diagnostic relaxations belong in a
# separate output tree and may not silently weaken a qualified matrix.
[[ "${K3_PAIR_REQUIRE_TOKEN_EXACT:-1}" == 1 ]] \
  || die 'K3_PAIR_REQUIRE_TOKEN_EXACT must be 1'
[[ "${K3_PAIR_MAX_RUNTIME_DISABLES:-0}" == 0 ]] \
  || die 'K3_PAIR_MAX_RUNTIME_DISABLES must be 0'
require_no_swap_growth=${K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH:-1}
[[ "$require_no_swap_growth" == 1 ]] \
  || die 'K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH must be 1'
probe_drafts=${K3_UAG_PROBE_DRAFTS:-2}
max_drafts=${K3_UAG_MAX_DRAFTS:-7}
[[ "$probe_drafts" =~ ^[0-9]+$ ]] && (( probe_drafts >= 1 )) \
  || die 'K3_UAG_PROBE_DRAFTS must be a positive integer'
[[ "$max_drafts" =~ ^[0-9]+$ ]] && (( max_drafts >= 1 && max_drafts <= 7 )) \
  || die 'K3_UAG_MAX_DRAFTS must be an integer in [1,7]'
(( probe_drafts <= max_drafts )) \
  || die 'K3_UAG_PROBE_DRAFTS must not exceed K3_UAG_MAX_DRAFTS'

# Arm order and lengths change which process inherits a warmer page cache, so
# both are experiment inputs and must invalidate resumable evidence.
arm_order=${K3_PAIR_ARM_ORDER:-alternate}
[[ "$arm_order" == p0-first || "$arm_order" == p1-first || "$arm_order" == alternate ]] \
  || die 'K3_PAIR_ARM_ORDER must be p0-first, p1-first, or alternate'
read -r -a lengths <<<"${K3_PAIR_LENGTHS:-8 32 64}"
(( ${#lengths[@]} > 0 )) || die 'K3_PAIR_LENGTHS must not be empty'
for max_new in "${lengths[@]}"; do
  [[ "$max_new" =~ ^[0-9]+$ ]] && (( max_new >= 4 && max_new <= 64 )) \
    || die 'K3_PAIR_LENGTHS entries must be integers in [4,64]'
done

mkdir -p -m 700 "$output_dir" "$output_dir/cases" "$output_dir/pairs"
progress="$output_dir/progress.log"

# Resuming across a code change silently pairs new P1 evidence with a stale P0.
# Every input that can move a token is hashed into one immutable fingerprint;
# a case is only reusable when its recorded fingerprint is byte-identical.
fingerprint_of() {
  local f
  {
    for f in "$0" "$runner" "$K3_DSPARK_BRIDGE" "$prompt_file" \
             "$DELTAFIN_ROOT/tools/kimi_run.py" \
             "$DELTAFIN_ROOT/tools/dspark_draft.py" \
             "$DELTAFIN_ROOT/tools/spec_decode.py" \
             "$DELTAFIN_ROOT/tools/row_exact_t.py" \
             "$DELTAFIN_ROOT/tools/spec_value_audit.py" \
             "$DELTAFIN_ROOT/tools/run_guarded_model.py" \
             "$DELTAFIN_ROOT/tools/analyze_prune_topk_run.py" \
             "$K3_DSPARK_ROOT/deltafin-dspark-manifest.json" \
             "$K3_DSPARK_ROOT/config.json"; do
      if [[ -f "$f" ]]; then
        printf '%s  %s\n' "$(sha256sum <"$f" | cut -d' ' -f1)" "${f##*/}"
      else
        printf 'ABSENT  %s\n' "${f##*/}"
      fi
    done
    printf 'shortconv=%s\n' "${K3_SHORTCONV:-auto}"
    printf 'shortconv_auto_max_t=%s\n' "${K3_SHORTCONV_AUTO_MAX_T:-1}"
    printf 'target_commit=%s\n' "${K3_DSPARK_TARGET_COMMIT:-row-exact-T}"
    printf 'probe_drafts=%s\n' "$probe_drafts"
    printf 'max_drafts=%s\n' "$max_drafts"
    printf 'row_exact_t=%s\n' "${K3_ROW_EXACT_T:-1}"
    printf 'kda_recurrent_t=%s\n' "${K3_KDA_RECURRENT_T:-1}"
    printf 'spec_audit=%s\n' "${K3_SPEC_AUDIT:-0}"
    printf 'skip_first_steps=%s\n' "${K3_DSPARK_SKIP_FIRST_STEPS:-0}"
    printf 'require_no_system_swap_growth=%s\n' "$require_no_swap_growth"
    printf 'arm_order=%s\n' "$arm_order"
    printf 'lengths=%s\n' "${lengths[*]}"
  } | sha256sum | cut -d' ' -f1
}
experiment_fingerprint=$(fingerprint_of)
printf '%s\n' "$experiment_fingerprint" >"$output_dir/experiment-fingerprint.txt"

validate_case() {
  local arm=$1 max_new=$2 out=$3
  for file in summary.json guard.json events.jsonl launcher-wall-s.txt \
              stdout.log stderr.log swapfree-before-kb.txt \
              swapfree-after-kb.txt experiment-fingerprint.txt \
              shortconv-effective.json; do
    [[ -f "$out/$file" && ! -L "$out/$file" ]] || die "$arm evidence is incomplete: $file"
  done
  jq -e --argjson max_new "$max_new" '
    .status == "ok" and
    .valid_resource_and_cuda_gates == true and
    .top_k == 16 and
    .output_tokens >= 1 and .output_tokens <= $max_new and
    .event_config.device == "cuda" and
    .structural_pruning.active == true and
    (.structural_pruning.active_layers | length) == 68 and
    (.structural_pruning.skipped_layers | length) == 25 and
    .cuda_moe.active == true and
    .cuda_moe.sync_fallbacks == 0 and
    .swap.cgroup_bytes == 0 and
    .swap.process_bytes == 0
  ' "$out/summary.json" >/dev/null || die "$arm summary failed its contract"
  jq -e '
    .memory_max_bytes == 107374182400 and
    .memory_swap_max_bytes == 0 and
    .checks.concurrent_kimi_clear == true and
    .checks.protected_workload_clear == true and
    .checks.two_process_scans_clear == true and
    .checks.unrelated_same_uid_nvidia_uvm_clients_clear == true
  ' "$out/guard.json" >/dev/null || die "$arm guard evidence failed"
  jq -e 'type == "object" and length > 0' \
    "$out/shortconv-effective.json" >/dev/null \
    || die "$arm ShortConv evidence failed its contract"
  if [[ "$arm" == P0 ]]; then
    jq -e -s '
      (map(select(.event == "run_start")) | length) == 1 and
      (map(select(.event == "run_end")) | length) == 1 and
      (map(select(.event == "run_start"))[0].config.performance_environment.K3_SPEC == "0") and
      (map(select(.event == "run_start"))[0].config.performance_environment.K3_SPEC_AUDIT == "0") and
      (map(select(.event == "run_start"))[0].config.universal_draft_requested == false) and
      (map(select(.event == "run_end"))[0].runtime.universal_draft == null)
    ' "$out/events.jsonl" >/dev/null || die 'P0 unexpectedly loaded a drafter'
  else
    # A run where DSpark proposed but nothing was ever accepted is not a
    # speculative-decoding sample at all -- it is the target path plus
    # overhead.  Requiring accepted_drafts > 0 and runtime_disables == 0 keeps
    # such runs out of the performance table instead of qualifying them.
    jq -e -s '
      (map(select(.event == "run_start")) | length) == 1 and
      (map(select(.event == "run_end")) | length) == 1 and
      (map(select(.event == "run_start"))[0].config.performance_environment.K3_SPEC == "1") and
      (map(select(.event == "run_start"))[0].config.performance_environment.K3_SPEC_AUDIT == "0") and
      (map(select(.event == "run_start"))[0].config.performance_environment.K3_DSPARK_REPLAY_ORACLE == "0") and
      (map(select(.event == "run_start"))[0].config.performance_environment.K3_DSPARK_VALUE_AUDIT == "0") and
      (map(select(.event == "run_start"))[0].config.performance_environment.K3_DSPARK_TRACE_LAYER == "") and
      (map(select(.event == "run_start"))[0].config.universal_draft_requested == true) and
      (map(select(.event == "run_end"))[0].runtime.universal_draft) as $draft |
      $draft.source == "native-dspark" and
      $draft.failures == 0 and
      $draft.state_failures == 0 and
      $draft.proposal_aborts == 0 and
      ($draft.runtime_disables | tonumber) == 0 and
      $draft.submitted_drafts > 0 and
      $draft.accepted_drafts > 0 and
      $draft.request_active == false and
      $draft.proposal_active == false
    ' "$out/events.jsonl" >/dev/null || die 'P1 DSpark evidence failed its contract'
    # The commit mode that actually ran must be the one this matrix requested.
    jq -e -s --arg want "${K3_DSPARK_TARGET_COMMIT:-row-exact-T}" '
      [ .[] | select(.event == "decode_step") | .speculation
        | if type == "array" then .[] else . end
        | .rollback_executed // empty ] as $modes
      | ($modes | length) > 0
      and (if $want == "row-exact-T"
           then ($modes | all(. == "row-exact-T-replay"))
           elif $want == "replay"
           then ($modes | all(. == "state-replay"))
           elif $want == "sequential"
           then (($modes | any(. == "sequential-rerun"))
                 and ($modes | all(. == "none" or . == "sequential-rerun")))
           else false end)
    ' "$out/events.jsonl" >/dev/null \
      || die "P1 did not run the requested ${K3_DSPARK_TARGET_COMMIT:-row-exact-T} target commit"
    [[ -f "$out/verifier-width.json" && ! -L "$out/verifier-width.json" ]] \
      || die 'P1 evidence is incomplete: verifier-width.json'
    jq -e --argjson cap "$((max_drafts + 1))" \
      '.n > 0 and .min >= 1 and .max <= .cap and .cap == $cap' \
      "$out/verifier-width.json" >/dev/null \
      || die 'P1 verifier-width evidence failed its contract'
    ! grep -Fq 'failed safely' "$out/stderr.log" \
      || die 'P1 used a safe fallback and is not a qualified performance sample'
  fi
}

run_case() {
  local arm=$1 max_new=$2
  local lower=${arm,,}
  local out="$output_dir/cases/${lower}-${max_new}"
  if [[ -f "$out/summary.json" ]]; then
    local recorded=''
    [[ -f "$out/experiment-fingerprint.txt" ]] \
      && recorded=$(<"$out/experiment-fingerprint.txt")
    if [[ "$recorded" == "$experiment_fingerprint" ]]; then
      validate_case "$arm" "$max_new" "$out"
      printf '%s\tarm=%s\tmax_new=%s\tstatus=skip-qualified\n' \
        "$(date -u +%FT%TZ)" "$arm" "$max_new" >>"$progress"
      return
    fi
    # Stale inputs: quarantine rather than delete so the old evidence survives.
    local stale="$output_dir/stale/${lower}-${max_new}-$(date -u +%Y%m%dT%H%M%S)"
    mkdir -p -m 700 "$output_dir/stale"
    mv -- "$out" "$stale"
    printf '%s\tarm=%s\tmax_new=%s\tstatus=stale-fingerprint-requeued\n' \
      "$(date -u +%FT%TZ)" "$arm" "$max_new" >>"$progress"
  fi
  [[ ! -e "$out" ]] || die "incomplete $arm output exists: $out"

  local stdout_log stderr_log start_ns end_ns wall_s status unit
  stdout_log=$(mktemp -- "$output_dir/.${lower}-${max_new}.stdout.XXXXXX")
  stderr_log=$(mktemp -- "$output_dir/.${lower}-${max_new}.stderr.XXXXXX")
  unit="k3-${lower}-${max_new}-$(date -u +%Y%m%dT%H%M%S)-$$"
  start_ns=$(date +%s%N)
  local -a launch=(
    systemd-run --user --wait --pipe --collect
    --unit="$unit" --property=Type=exec
    --property=MemoryMax=100G --property=MemorySwapMax=0
    --setenv="DELTAFIN_ROOT=$DELTAFIN_ROOT"
    --setenv="DELTAFIN_PYTHON=$DELTAFIN_PYTHON"
    --setenv=DELTAFIN_PROTECTED_PROCESS_PATTERN
    --setenv=DELTAFIN_PROTECTED_PROCESS_MARKERS
  )
  # Every knob the fingerprint records must actually reach the case, or the
  # matrix claims a configuration it never ran.  Forward only what is set so
  # the case runner keeps owning the defaults.
  local knob
  launch+=(--setenv="K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH=$require_no_swap_growth")
  for knob in K3_SHORTCONV K3_SHORTCONV_AUTO_MAX_T K3_SPEC_AUDIT; do
    [[ -n "${!knob:-}" ]] && launch+=(--setenv="$knob=${!knob}")
  done
  if [[ "$arm" == P1 ]]; then
    launch+=(
      --setenv="K3_DSPARK_BRIDGE=$K3_DSPARK_BRIDGE"
      --setenv="K3_DSPARK_ROOT=$K3_DSPARK_ROOT"
    )
    for knob in K3_DSPARK_TARGET_COMMIT K3_UAG_PROBE_DRAFTS K3_UAG_MAX_DRAFTS \
                K3_ROW_EXACT_T K3_KDA_RECURRENT_T K3_DSPARK_SKIP_FIRST_STEPS; do
      [[ -n "${!knob:-}" ]] && launch+=(--setenv="$knob=${!knob}")
    done
  fi
  set +e
  "${launch[@]}" "$runner" "p0p1-${max_new}" "$max_new" \
    "$prompt_file" "$out" "$arm" >"$stdout_log" 2>"$stderr_log"
  status=$?
  set -e
  end_ns=$(date +%s%N)
  wall_s=$(awk -v start="$start_ns" -v end="$end_ns" \
    'BEGIN {printf "%.9f", (end-start)/1000000000}')
  [[ -d "$out" && ! -L "$out" ]] || mkdir -m 700 -- "$out"
  mv -- "$stdout_log" "$out/systemd.stdout.log"
  mv -- "$stderr_log" "$out/systemd.stderr.log"
  printf '%s\n' "$wall_s" >"$out/launcher-wall-s.txt"
  printf '%s\n' "$experiment_fingerprint" >"$out/experiment-fingerprint.txt"
  (( status == 0 )) || die "$arm max_new=$max_new failed with status $status"
  validate_case "$arm" "$max_new" "$out"
  printf '%s\tarm=%s\tmax_new=%s\tstatus=qualified\n' \
    "$(date -u +%FT%TZ)" "$arm" "$max_new" >>"$progress"
}

write_pair() {
  local max_new=$1
  local p0="$output_dir/cases/p0-${max_new}"
  local p1="$output_dir/cases/p1-${max_new}"
  local p0_ids p1_ids pair_tmp
  p0_ids=$(jq -c '.completion_token_ids' "$p0/summary.json")
  p1_ids=$(jq -c '.completion_token_ids' "$p1/summary.json")
  # Token equality is the lossless-speculation claim.  This publication runner
  # never records an inexact pair as qualified evidence.
  if [[ "$p0_ids" != "$p1_ids" ]]; then
    die "P0/P1 token mismatch at max_new=$max_new"
  fi
  pair_tmp="$output_dir/pairs/.${max_new}.json.tmp"
  jq -n \
    --arg schema 'deltafin.python-p0-p1-pair.v1' \
    --argjson max_new "$max_new" \
    --argjson p0_wall "$(<"$p0/launcher-wall-s.txt")" \
    --argjson p1_wall "$(<"$p1/launcher-wall-s.txt")" \
    --argjson p0_swap "$(( $(<"$p0/swapfree-before-kb.txt") - $(<"$p0/swapfree-after-kb.txt") ))" \
    --argjson p1_swap "$(( $(<"$p1/swapfree-before-kb.txt") - $(<"$p1/swapfree-after-kb.txt") ))" \
    --slurpfile p0 "$p0/summary.json" \
    --slurpfile p1 "$p1/summary.json" \
    --slurpfile p1_events "$p1/events.jsonl" '
      ($p1_events | map(select(.event == "run_end"))[0].runtime.universal_draft) as $draft |
      {
        schema: $schema,
        max_new: $max_new,
        exact_relative_to_structural68: ($p0[0].completion_token_ids == $p1[0].completion_token_ids),
        output_tokens: $p0[0].output_tokens,
        p0_output_tokens: ($p0[0].completion_token_ids | length),
        p1_output_tokens: ($p1[0].completion_token_ids | length),
        system_swap_used_kb: { p0: $p0_swap, p1: $p1_swap },
        p1_speculative_tokens: ($draft.emitted_tokens),
        p0: {
          decode_tps: $p0[0].decode_tps,
          ttft_seconds: $p0[0].ttft_seconds,
          total_seconds: $p0[0].total_seconds,
          launcher_wall_seconds: $p0_wall,
          decode_physical_read_bytes: $p0[0].decode_physical_read_bytes,
          cgroup_memory_peak_bytes: $p0[0].cgroup_memory_peak_bytes
        },
        p1: {
          decode_tps: $p1[0].decode_tps,
          ttft_seconds: $p1[0].ttft_seconds,
          total_seconds: $p1[0].total_seconds,
          launcher_wall_seconds: $p1_wall,
          decode_physical_read_bytes: $p1[0].decode_physical_read_bytes,
          cgroup_memory_peak_bytes: $p1[0].cgroup_memory_peak_bytes,
          dspark: $draft
        },
        deltas: {
          decode_tps_percent: ((($p1[0].decode_tps / $p0[0].decode_tps) - 1) * 100),
          ttft_percent: ((($p1[0].ttft_seconds / $p0[0].ttft_seconds) - 1) * 100),
          total_seconds_percent: ((($p1[0].total_seconds / $p0[0].total_seconds) - 1) * 100),
          launcher_wall_percent: ((($p1_wall / $p0_wall) - 1) * 100),
          decode_physical_read_percent: ((($p1[0].decode_physical_read_bytes / $p0[0].decode_physical_read_bytes) - 1) * 100)
        }
      }
    ' >"$pair_tmp"
  mv -- "$pair_tmp" "$output_dir/pairs/${max_new}.json"
}

index=0
for max_new in "${lengths[@]}"; do
  case "$arm_order" in
    p0-first) first=P0 second=P1 ;;
    p1-first) first=P1 second=P0 ;;
    *) if (( index % 2 == 0 )); then first=P0 second=P1; else first=P1 second=P0; fi ;;
  esac
  printf '%s\tmax_new=%s\torder=%s-then-%s\n' \
    "$(date -u +%FT%TZ)" "$max_new" "$first" "$second" >>"$progress"
  run_case "$first" "$max_new"
  run_case "$second" "$max_new"
  write_pair "$max_new"
  index=$((index + 1))
done

pair_files=()
for max_new in "${lengths[@]}"; do pair_files+=("$output_dir/pairs/${max_new}.json"); done
matrix_tmp="$output_dir/.matrix.json.tmp"
jq -s --arg fp "$experiment_fingerprint" --arg order "$arm_order" \
  '{schema:"deltafin.python-p0-p1-matrix.v1",
    experiment_fingerprint:$fp, arm_order:$order, pairs:.}' \
  "${pair_files[@]}" >"$matrix_tmp"
mv -- "$matrix_tmp" "$output_dir/matrix.json"

# Acceptance-path coverage: a matrix that only ever saw full acceptance has not
# exercised rollback.  Report it rather than assert it, so the gap is visible.
coverage_tmp="$output_dir/.coverage.json.tmp"
jq -s '[ .[] | select(.event == "decode_step") | .speculation
         | if type == "array" then .[] else . end
         | select(.rollback_reason != null) | .rollback_reason ] as $r
       | { schema: "deltafin.python-p1-acceptance-coverage.v1",
           counts: ($r | group_by(.) | map({key: .[0], value: length}) | from_entries),
           saw_full_accept:    ($r | any(. == "full_accept")),
           saw_partial_accept: ($r | any(. == "partial_accept")),
           saw_eos:            ($r | any(. == "eos")),
           saw_output_budget:  ($r | any(. == "output_budget")) }' \
  "$output_dir"/cases/p1-*/events.jsonl >"$coverage_tmp" 2>/dev/null \
  || printf '{"schema":"deltafin.python-p1-acceptance-coverage.v1","error":"unavailable"}\n' >"$coverage_tmp"
mv -- "$coverage_tmp" "$output_dir/acceptance-coverage.json"
printf '%s\n' 'Python structural68 P0/P1 matrix completed'
