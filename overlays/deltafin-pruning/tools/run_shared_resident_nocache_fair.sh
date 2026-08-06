#!/usr/bin/env bash
# Three rotated fresh-child pairs for deterministic shared-expert residency.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
out=${1:-"$root/bench-results/shared-resident-nocache-fair-$(date -u +%Y%m%dT%H%M%SZ)"}
runner="$root/tools/run_prune_structural_discovery.sh"
mask68='0,1,2,3,4,5,6,7,8,9,10,11,12,17,18,19,20,21,22,23,24,33,34,35,36,44,45,46,47,48,53,54,55,56,57,58,59,60,62,63,64,65,66,67,68,69,70,71,72,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92'
required_shared_bytes=8854685696

if [[ -z "${INVOCATION_ID:-}" ]]; then
  echo 'run inside one user-systemd transient' >&2
  exit 64
fi
mkdir -p "$out"
printf 'pair\tposition\tarm\tresult_dir\n' >"$out/batch-events.tsv"

run_one() {
  local pair=$1 position=$2 arm=$3 shared_gib=0 required=0
  if [[ "$arm" == shared ]]; then
    shared_gib=9
    required=$required_shared_bytes
  fi
  local case_out="$out/p${pair}-${position}-${arm}"
  if pgrep -af "${DELTAFIN_PROTECTED_PROCESS_PATTERN:-a^}" >/dev/null; then
    echo 'protected MusicGen appeared; stopping fair matrix' >&2
    exit 75
  fi
  if pgrep -af '[k]imi_run.py' >/dev/null; then
    echo 'concurrent Kimi appeared; stopping fair matrix' >&2
    exit 75
  fi
  env K3_LAYER_IO_TELEMETRY=1 K3_PREAD_NOCACHE=1 \
      K3_SHARED_RESIDENT_GB="$shared_gib" \
      K3_REQUIRE_SHARED_RESIDENT_BYTES="$required" \
      K3_PRUNE_LAYER_MASK="$mask68" K3_PRUNE_COMBO_TOP_K=16 \
      K3_QUALITY_GATE=0 K3_DISCOVERY_MAX_NEW=10 \
      /bin/bash "$runner" 68 0 2 "$case_out"
  /usr/bin/jq -e \
    '.valid_resource_and_cuda_gates == true and .performance_comparable == true' \
    "$case_out/summary.json" >/dev/null
  printf '%s\t%s\t%s\t%s\n' "$pair" "$position" "$arm" "$case_out" \
    >>"$out/batch-events.tsv"
}

run_one 1 first  baseline
run_one 1 second shared
run_one 2 first  shared
run_one 2 second baseline
run_one 3 first  baseline
run_one 3 second shared

python3 \
  "$root/tools/summarize_shared_resident_campaign.py" "$out" \
  --output "$out/paired-analysis.json" --summary "$out/ROUND_SUMMARY.md"
printf 'shared-resident fair matrix complete: %s\n' "$out"
