#!/usr/bin/env bash
# Three sequential, rotated 68-vs-66 structural-pruning performance pairs.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
out=${1:-"$root/bench-results/prune-68-66-fair-$(date -u +%Y%m%dT%H%M%SZ)"}
runner="$root/tools/run_prune_structural_discovery.sh"
prompt='用不超过20个中文字符回答：什么是双因素认证？'
mask68='0,1,2,3,4,5,6,7,8,9,10,11,12,17,18,19,20,21,22,23,24,33,34,35,36,44,45,46,47,48,53,54,55,56,57,58,59,60,62,63,64,65,66,67,68,69,70,71,72,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92'
mask66='0,1,2,3,4,5,6,7,8,9,10,11,12,17,18,19,20,21,22,23,24,34,35,36,44,45,46,47,48,54,55,56,57,58,59,60,62,63,64,65,66,67,68,69,70,71,72,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92'

if [[ -z "${INVOCATION_ID:-}" ]]; then
  echo 'run inside one user-systemd transient' >&2
  exit 64
fi
mkdir -p "$out"
printf 'pair\tposition\tactive\tresult_dir\n' >"$out/batch-events.tsv"

run_one() {
  local pair=$1 position=$2 active=$3 mask=$4
  local case_out="$out/p${pair}-${position}-a${active}"
  if pgrep -af "${DELTAFIN_PROTECTED_PROCESS_PATTERN:-a^}" >/dev/null; then
    echo 'protected workload appeared; stopping fair matrix' >&2
    exit 75
  fi
  if pgrep -af '[k]imi_run.py' >/dev/null; then
    echo 'concurrent Kimi appeared; stopping fair matrix' >&2
    exit 75
  fi
  env K3_PRUNE_LAYER_MASK="$mask" K3_PRUNE_COMBO_TOP_K=16 \
      K3_QUALITY_GATE=0 K3_DISCOVERY_MAX_NEW=8 \
      K3_DISCOVERY_PROMPT="$prompt" \
      /bin/bash "$runner" "$active" 0 2 "$case_out"
  /usr/bin/jq -e \
    '.valid_resource_and_cuda_gates == true and .performance_comparable == true' \
    "$case_out/summary.json" >/dev/null
  printf '%s\t%s\t%s\t%s\n' "$pair" "$position" "$active" "$case_out" \
    >>"$out/batch-events.tsv"
}

# Rotate order to reduce monotonic page-cache and temperature bias.
run_one 1 first  68 "$mask68"
run_one 1 second 66 "$mask66"
run_one 2 first  66 "$mask66"
run_one 2 second 68 "$mask68"
run_one 3 first  68 "$mask68"
run_one 3 second 66 "$mask66"

printf 'fair matrix complete: %s\n' "$out"
