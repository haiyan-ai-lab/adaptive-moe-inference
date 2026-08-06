#!/usr/bin/env bash
# One fresh-child 32-token baseline/shared pair to measure admission amortization.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
out=${1:-"$root/bench-results/shared-resident-long32-$(date -u +%Y%m%dT%H%M%SZ)"}
runner="$root/tools/run_prune_structural_discovery.sh"
python_bin=python3
mask68='0,1,2,3,4,5,6,7,8,9,10,11,12,17,18,19,20,21,22,23,24,33,34,35,36,44,45,46,47,48,53,54,55,56,57,58,59,60,62,63,64,65,66,67,68,69,70,71,72,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92'
required_shared_bytes=8854685696
prompt='用两句话说明双因素认证的工作原理，并给出一个实际例子。'

if [[ -z "${INVOCATION_ID:-}" ]]; then
  echo 'run inside one user-systemd transient' >&2
  exit 64
fi
mkdir -p "$out"
printf 'position\tarm\tresult_dir\n' >"$out/batch-events.tsv"

run_one() {
  local position=$1 arm=$2 shared_gib=0 required=0
  if [[ "$arm" == shared ]]; then
    shared_gib=9
    required=$required_shared_bytes
  fi
  local case_out="$out/${position}-${arm}"
  env K3_LAYER_IO_TELEMETRY=1 K3_PREAD_NOCACHE=1 \
      K3_SHARED_RESIDENT_GB="$shared_gib" \
      K3_REQUIRE_SHARED_RESIDENT_BYTES="$required" \
      K3_PRUNE_LAYER_MASK="$mask68" K3_PRUNE_COMBO_TOP_K=16 \
      K3_QUALITY_GATE=0 K3_LONG_DECODE_DISCOVERY=1 \
      K3_DISCOVERY_MAX_NEW=32 K3_DISCOVERY_PROMPT="$prompt" \
      /bin/bash "$runner" 68 0 2 "$case_out"
  /usr/bin/jq -e \
    '.valid_resource_and_cuda_gates == true and .performance_comparable == true' \
    "$case_out/summary.json" >/dev/null
  printf '%s\t%s\t%s\n' "$position" "$arm" "$case_out" >>"$out/batch-events.tsv"
}

run_one first baseline
run_one second shared

"$python_bin" "$root/tools/analyze_residency_pair.py" \
  "$out/first-baseline/summary.json" "$out/second-shared/summary.json" \
  --output "$out/pair-analysis.json" >"$out/analyze.stdout"

"$python_bin" - "$out" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
report = json.loads((root / "pair-analysis.json").read_text())
baseline = report["baseline"]
candidate = report["candidate"]
ratios = report["ratios"]
exact = report["exact_output"]
enough_tokens = min(baseline["output_tokens"], candidate["output_tokens"]) >= 24
long_gate = bool(
    report["valid"]
    and exact
    and enough_tokens
    and ratios["decode_tps"] is not None
    and ratios["decode_tps"] >= 1.08
    and ratios["e2e_output_tps"] is not None
    and ratios["e2e_output_tps"] >= 1.05
)
summary = [
    "# ROUND SUMMARY — shared-resident 32-token amortization discovery",
    "",
    "Single discovery only; not a stable recommendation.",
    "",
    f"- Exact output: `{exact}`",
    f"- Output tokens: baseline `{baseline['output_tokens']}`, shared `{candidate['output_tokens']}`",
    f"- Decode TPS ratio: `{ratios['decode_tps']:.5f}x`",
    f"- E2E output TPS ratio: `{ratios['e2e_output_tps']:.5f}x`",
    f"- Total-time ratio: `{ratios['total_seconds']:.5f}x`",
    f"- Physical read/token ratio: `{ratios['physical_read_bytes_per_token']:.5f}x`",
    f"- Long-output gate: `{'PASS' if long_gate else 'FAIL'}`",
    "",
    "Next if PASS: long-lived four-request service with startup admission separated.",
    "Rollback: unset `K3_SHARED_RESIDENT_GB` and `K3_REQUIRE_SHARED_RESIDENT_BYTES`.",
    "",
]
(root / "ROUND_SUMMARY.md").write_text("\n".join(summary))
(root / "long-gate.json").write_text(json.dumps({
    "schema": "deltafin.shared_resident_long32.v1",
    "single_discovery": True,
    "enough_tokens": enough_tokens,
    "long_output_gate": long_gate,
    "ratios": ratios,
}, indent=2, sort_keys=True) + "\n")
PY

printf 'shared-resident long32 discovery complete: %s\n' "$out"
