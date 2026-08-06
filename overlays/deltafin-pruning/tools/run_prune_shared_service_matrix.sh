#!/usr/bin/env bash
# Sequential baseline/lazy/preloaded shared-resident service discovery.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
out=${1:-"$root/bench-results/prune-shared-service-matrix-$(date -u +%Y%m%dT%H%M%SZ)"}
manifest=${2:-"$root/tools/prune_shared_service_manifest.json"}
runner="$root/tools/run_prune_shared_long_service.sh"
python_bin=python3

if [[ -z "${INVOCATION_ID:-}" ]]; then
  echo 'run inside one user-systemd transient' >&2
  exit 64
fi
if [[ -e "$out" ]]; then
  echo "output directory already exists: $out" >&2
  exit 2
fi
mkdir -p "$out"
printf 'mode\tresult_dir\n' >"$out/batch-events.tsv"

run_mode() {
  local mode=$1
  local result="$out/$mode"
  if pgrep -af "${DELTAFIN_PROTECTED_PROCESS_PATTERN:-a^}" >/dev/null; then
    echo 'protected MusicGen appeared; stopping service matrix' >&2
    exit 75
  fi
  if pgrep -af '[k]imi_run.py|[s]erve_openai.py|[p]rune_shared_service_benchmark.py' >/dev/null; then
    echo 'concurrent Kimi/OpenAI service appeared; stopping service matrix' >&2
    exit 75
  fi
  if pgrep -af '[l]lama-server|[s]d-webui|stable-diffusion.*[l]aunch.py' >/dev/null; then
    echo 'background GPU model service appeared; stopping service matrix' >&2
    exit 75
  fi
  /bin/bash "$runner" "$result" "$manifest" "$mode"
  /usr/bin/jq -e '.valid == true and .service_mode == $mode' \
    --arg mode "$mode" "$result/verification.json" >/dev/null
  printf '%s\t%s\n' "$mode" "$result" >>"$out/batch-events.tsv"
}

run_mode baseline
run_mode lazy
run_mode preloaded

"$python_bin" "$root/tools/summarize_prune_shared_service_matrix.py" "$out" \
  --output "$out/matrix-summary.json" --summary "$out/ROUND_SUMMARY.md"
printf 'shared-resident service matrix complete: %s\n' "$out"
