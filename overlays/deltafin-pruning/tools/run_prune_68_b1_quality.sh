#!/usr/bin/env bash
# Collect one structural-68 B1 semantic oracle under the authoritative chat
# template. Invoke inside user-systemd MemoryMax=100G/MemorySwapMax=0.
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

mask='0,1,2,3,4,5,6,7,8,9,10,11,12,17,18,19,20,21,22,23,24,33,34,35,36,44,45,46,47,48,53,54,55,56,57,58,59,60,62,63,64,65,66,67,68,69,70,71,72,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92'

env K3_MEMORY_MAX_GIB=100 K3_DISCOVERY_PROMPT="$prompt" \
  K3_DISCOVERY_MAX_NEW=50 K3_QUALITY_GATE=1 K3_QUALITY_EARLY_STOP=1 \
  K3_PRUNE_LAYER_MASK="$mask" \
  /usr/bin/bash "$root/tools/run_prune_structural_discovery.sh" \
    68 0 2 "$out"
