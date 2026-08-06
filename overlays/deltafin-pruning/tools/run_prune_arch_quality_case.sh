#!/usr/bin/env bash
# Run one manifest-defined 93/68/MLA-complete64/MLA-complete56 quality case.
# Invoke only from user systemd with MemoryMax=100G and MemorySwapMax=0.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
profile=${1:?usage: $0 PROFILE OUTPUT_DIR}
out=${2:?usage: $0 PROFILE OUTPUT_DIR}
manifest="$root/tools/oracles/prune_arch_quality_manifest.json"
prompt_file="$root/tools/oracles/prune_arch_quality.prompt.txt"
venv=${DELTAFIN_PYTHON:-python3}

case "$profile" in full93|structural68|mla64_v1|chat64_v1|mla64_earlyguard_v2) ;; *) echo 'unsupported or paused profile' >&2; exit 2 ;; esac
if [[ -z "${INVOCATION_ID:-}" ]]; then
  echo 'refusing direct full-model run; invoke from user systemd' >&2
  exit 64
fi

prompt=$(<"$prompt_file")
expected_prompt=$(jq -er '.prompt' "$manifest")
if [[ "$prompt" != "$expected_prompt" || -z "$prompt" || "$prompt" == *$'\n'* ]]; then
  echo 'prompt file differs from manifest or is not exactly one line' >&2
  exit 2
fi
active_layers=$(jq -er --arg profile "$profile" '.profiles[$profile].active_layers | length' "$manifest")
mask=$(jq -er --arg profile "$profile" '.profiles[$profile].active_layers | map(tostring) | join(",")' "$manifest")
mkdir -p "$out"
"$venv" "$root/tools/validate_prune_arch_profile.py" "$manifest" "$profile" \
  --output "$out/architecture-preflight.json"
mask_sha256=$(jq -er '.mask_sha256' "$out/architecture-preflight.json")
jq --arg profile "$profile" --arg prompt_sha256 "$(sha256sum "$prompt_file" | awk '{print $1}')" \
  --arg mask_sha256 "$mask_sha256" --slurpfile preflight "$out/architecture-preflight.json" \
  '{schema, profile:$profile, prompt, max_new, checkpoints, evaluation_priority,
    acceptance, architecture, selected_profile:.profiles[$profile],
    prompt_sha256:$prompt_sha256, mask_sha256:$mask_sha256,
    architecture_preflight:$preflight[0]}' "$manifest" >"$out/architecture-contract.json"

common_env=(
  K3_MEMORY_MAX_GIB=100
  K3_MAX_SYSTEM_SWAP_GROWTH_MIB=512
  K3_DISCOVERY_PROMPT="$prompt"
  K3_DISCOVERY_MAX_NEW=64
  K3_QUALITY_GATE=1
  K3_QUALITY_EARLY_STOP=0
  K3_LAYER_IO_TELEMETRY=1
)
if [[ "$profile" == full93 ]]; then
  env "${common_env[@]}" K3_DISCOVERY_BASELINE=1 \
    /usr/bin/bash "$root/tools/run_prune_structural_discovery.sh" 93 0 2 "$out"
else
  env "${common_env[@]}" K3_DISCOVERY_BASELINE=0 K3_PRUNE_LAYER_MASK="$mask" \
    /usr/bin/bash "$root/tools/run_prune_structural_discovery.sh" \
      "$active_layers" 0 2 "$out"
fi

"$venv" "$root/tools/extract_quality_checkpoints.py" "$out/events.jsonl" \
  --checkpoints 16,32,50,64 --output "$out/checkpoints.json"
"$venv" "$root/tools/validate_prune_arch_profile.py" "$manifest" "$profile" \
  --contract "$out/architecture-contract.json" --summary "$out/summary.json" \
  --output "$out/architecture-runtime-validation.json"
