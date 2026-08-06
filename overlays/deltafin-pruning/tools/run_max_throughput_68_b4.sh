#!/usr/bin/env bash
# Compatibility runner for the fastest observed structural-68 B4 discovery.
# It is not the later row-exact baseline: one row diverges from its independent
# B1 oracle. Audit mode must therefore remain fail-visible.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
out=${1:-"$root/bench-results/max-throughput-68-b4-$(date -u +%Y%m%dT%H%M%SZ)"}

export K3_B4_LM_HEAD_MAX_T=4
export K3_B4_ORACLE_MODE=audit
export K3_B4_CLASSIFICATION=approximate_bulk_throughput_discovery
export K3_MEMORY_MAX_GIB=96
exec /usr/bin/bash "$root/tools/run_prune_68_b4_discovery.sh" "$out"
