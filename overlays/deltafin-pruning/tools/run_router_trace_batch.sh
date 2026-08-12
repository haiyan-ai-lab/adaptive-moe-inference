#!/usr/bin/env bash
# Sequential, bounded route-trace collector. Every child is Top-16 observation
# only. If protected workload appears, kill only this batch's own child session.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
out_root=${1:?usage: $0 OUTPUT_DIR [REPETITIONS]}
repetitions=${2:-1}
single="$root/tools/run_prune_topk_chat_quality_smoke.sh"
protected_workload_re="${DELTAFIN_PROTECTED_PROCESS_PATTERN:-a^}"

case "$repetitions" in
  ''|*[!0-9]*|0) echo "REPETITIONS must be positive integer" >&2; exit 2 ;;
esac
mkdir -p "$out_root"

labels=(code math science en_daily zh_daily)
prompts=(
  "Answer in ten words or fewer: What does Python's with statement guarantee?"
  "Answer in one sentence using at most 20 words: Is 17 a prime number?"
  "Answer in one sentence using at most 20 words: How do randomized controlled trials reduce confounding?"
  "Answer in one sentence using at most 20 words: What is two-factor authentication?"
  "用不超过15字回答：如何备份重要文件？"
)

if pgrep -af "$protected_workload_re" >/dev/null; then
  echo "protected workload present; refusing trace batch" >&2
  exit 75
fi

for rep in $(seq 1 "$repetitions"); do
  for index in "${!labels[@]}"; do
    label=${labels[$index]}
    prompt=${prompts[$index]}
    out="$out_root/${label}-r${rep}"
    if pgrep -af "$protected_workload_re" >/dev/null; then
      echo "protected workload appeared; stopping before ${label}" >&2
      exit 75
    fi
    if pgrep -af '[k]imi_run.py' >/dev/null; then
      echo "Kimi process already present; refusing concurrent trace child" >&2
      exit 75
    fi
    printf '{"event":"trace_child_start","label":"%s","rep":%s}\n' "$label" "$rep" >>"$out_root/batch-events.jsonl"
    setsid env K3_TRACE_OVERRIDE=buffered K3_QUALITY_PROMPT="$prompt" \
      /bin/bash "$single" 16 "$out" &
    child=$!
    stopped_for_protected_workload=0
    while kill -0 "$child" 2>/dev/null; do
      if pgrep -af "$protected_workload_re" >/dev/null; then
        stopped_for_protected_workload=1
        kill -TERM -- "-$child" 2>/dev/null || true
        break
      fi
      sleep 5
    done
    set +e
    wait "$child"
    status=$?
    set -e
    if (( stopped_for_protected_workload )); then
      printf '{"event":"trace_child_stopped_for_protected_workload","label":"%s","rep":%s}\n' "$label" "$rep" >>"$out_root/batch-events.jsonl"
      exit 75
    fi
    if (( status != 0 )); then
      printf '{"event":"trace_child_failed","label":"%s","rep":%s,"status":%s}\n' "$label" "$rep" "$status" >>"$out_root/batch-events.jsonl"
      exit "$status"
    fi
    printf '{"event":"trace_child_done","label":"%s","rep":%s}\n' "$label" "$rep" >>"$out_root/batch-events.jsonl"
  done
done
