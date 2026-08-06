#!/usr/bin/env bash
# Collect one full-93 B1 chat answer for direct semantic/performance comparison
# with structural-68. Invoke inside user-systemd MemoryMax=100G and
# MemorySwapMax=0. One max-new=50 pass only; no shorter-cap reruns.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
domain=${1:?usage: $0 DOMAIN OUTPUT_DIR}
out=${2:?usage: $0 DOMAIN OUTPUT_DIR}
manifest=${K3_B4_QUALITY_MANIFEST:-"$root/tools/oracles/prune68_b4_quality_manifest.json"}
prompt=$(jq -er --arg domain "$domain" '.domains[] | select(.id == $domain) | .prompt' "$manifest")
count=$(jq -r --arg domain "$domain" '[.domains[] | select(.id == $domain)] | length' "$manifest")
if [[ "$count" != 1 ]]; then
  echo "quality domain must resolve exactly once: $domain" >&2
  exit 2
fi

# Fail closed against inherited pruning controls. The delegated runner receives
# only the explicit full-93 baseline switch.
unset K3_PRUNE_LAYER_MASK K3_PRUNE_MODE K3_PRUNE_ACTIVE_LAYERS
unset K3_PRUNE_MOE_BYPASS_LAYERS K3_PRUNE_SHARED_EXPERTS
unset K3_PRUNE_NONCRITICAL_TOP_K K3_PRUNE_CRITICAL_TOPK_LAYERS

env K3_MEMORY_MAX_GIB=100 K3_DISCOVERY_BASELINE=1 \
  K3_DISCOVERY_PROMPT="$prompt" K3_DISCOVERY_MAX_NEW=50 \
  K3_QUALITY_GATE=1 K3_QUALITY_EARLY_STOP=1 \
  /usr/bin/bash "$root/tools/run_prune_structural_discovery.sh" \
    93 0 2 "$out"
