#!/usr/bin/env bash
# One longest-pass chat64_v1 quality case. Invoke only from user systemd with
# MemoryMax=100G and MemorySwapMax=0. Quality acceptance remains manual/rubric.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
domain=${1:?usage: $0 DOMAIN OUTPUT_DIR}
out=${2:?usage: $0 DOMAIN OUTPUT_DIR}
suite="$root/tools/oracles/chat64_quality_suite.json"
profiles="$root/tools/oracles/prune_arch_quality_manifest.json"
venv=${DELTAFIN_PYTHON:-python3}
profile=chat64_v1

if [[ -z "${INVOCATION_ID:-}" ]]; then
  echo 'refusing direct full-model run; invoke from user systemd' >&2
  exit 64
fi
prompt=$(jq -er --arg domain "$domain" '.domains[$domain].prompt' "$suite")
max_new=$(jq -er '.max_new' "$suite")
checkpoints=$(jq -er '.checkpoints | map(tostring) | join(",")' "$suite")
mask=$(jq -er --arg profile "$profile" '.profiles[$profile].active_layers | map(tostring) | join(",")' "$profiles")
mkdir -p "$out"
printf '%s\n' "$prompt" >"$out/prompt.txt"

"$venv" "$root/tools/validate_prune_arch_profile.py" "$profiles" "$profile" \
  --output "$out/architecture-preflight.json"
mask_sha256=$(jq -er '.mask_sha256' "$out/architecture-preflight.json")
jq --arg domain "$domain" --arg profile "$profile" --arg prompt "$prompt" \
  --arg prompt_sha256 "$(sha256sum "$out/prompt.txt" | awk '{print $1}')" \
  --arg mask_sha256 "$mask_sha256" --slurpfile preflight "$out/architecture-preflight.json" \
  '{schema,profile:$profile,domain:$domain,max_new,checkpoints,chat,thinking,
    prompt:$prompt,prompt_sha256:$prompt_sha256,mask_sha256:$mask_sha256,
    required_concepts:.domains[$domain].required_concepts,
    architecture_preflight:$preflight[0]}' "$suite" >"$out/quality-contract.json"

env \
  K3_MEMORY_MAX_GIB=100 \
  K3_MAX_SYSTEM_SWAP_GROWTH_MIB=512 \
  K3_DISCOVERY_PROMPT="$prompt" \
  K3_DISCOVERY_MAX_NEW="$max_new" \
  K3_QUALITY_GATE=1 \
  K3_QUALITY_EARLY_STOP=0 \
  K3_LAYER_IO_TELEMETRY=1 \
  K3_PREAD_DEPTH=2 \
  K3_PREAD_RING=1 \
  K3_CUDA_STAGE_SLOTS=2 \
  K3_CUDA_UPLOAD_STREAM=1 \
  K3_CUDA_UPLOAD_PROFILE=1 \
  K3_CUDA_PREFILL_GROUPED=1 \
  K3_CUDA_PREFILL_GROUP_SIZE=4 \
  K3_CUDA_PREFILL_SLOTS=4 \
  K3_CUDA_PREFILL_COMPLETION_ORDER=0 \
  K3_PRUNE_LAYER_MASK="$mask" \
  /usr/bin/bash "$root/tools/run_prune_structural_discovery.sh" 64 0 2 "$out"

"$venv" "$root/tools/extract_quality_checkpoints.py" "$out/events.jsonl" \
  --checkpoints "$checkpoints" --output "$out/checkpoints.json"
"$venv" "$root/tools/validate_prune_arch_profile.py" "$profiles" "$profile" \
  --summary "$out/summary.json" --output "$out/architecture-runtime-validation.json"
