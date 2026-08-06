#!/usr/bin/env bash
# One chat64_v1 exact-token bridge from full-union prefill to validated g4/s4.
# Invoke only from user systemd with MemoryMax=100G and MemorySwapMax=0.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
out=${1:?usage: $0 OUTPUT_DIR}
py=${DELTAFIN_PYTHON:-python3}
oracle="$root/tools/oracles/chat64_code_python_oracle.json"
profiles="$root/tools/oracles/prune_arch_quality_manifest.json"
profile=chat64_v1

[[ ! -e "$out" ]] || { echo "output directory already exists: $out" >&2; exit 2; }
[[ -n "${INVOCATION_ID:-}" ]] || { echo 'requires user-systemd service' >&2; exit 76; }
cgroup_rel=$(awk -F: '$1 == "0" {print $3; exit}' /proc/self/cgroup)
memory_max="/sys/fs/cgroup${cgroup_rel}/memory.max"
swap_max="/sys/fs/cgroup${cgroup_rel}/memory.swap.max"
[[ -r "$memory_max" && "$(<"$memory_max")" == $((100 * 1024**3)) ]] || {
  echo 'requires user-systemd MemoryMax=100G' >&2; exit 76;
}
[[ -r "$swap_max" && "$(<"$swap_max")" == 0 ]] || {
  echo 'requires user-systemd MemorySwapMax=0' >&2; exit 76;
}
if pgrep -af "${DELTAFIN_PROTECTED_PROCESS_PATTERN:-a^}" >/dev/null; then
  echo 'protected MusicGen process present' >&2; exit 75
fi
if pgrep -af '[k]imi_run.py' >/dev/null; then
  echo 'Kimi process already present' >&2; exit 75
fi
available_kib=$(awk '/MemAvailable:/ {print $2; exit}' /proc/meminfo)
(( available_kib >= 64 * 1024 * 1024 )) || {
  echo "MemAvailable below 64 GiB: ${available_kib} KiB" >&2; exit 75;
}

prompt=$(jq -er '.prompt' "$oracle")
expect_ids=$(jq -ec '.completion_token_ids' "$oracle")
expect_text=$(jq -er '.completion_text' "$oracle")
mask=$(jq -er --arg profile "$profile" '.profiles[$profile].active_layers | map(tostring) | join(",")' "$profiles")
tmpdir=$(mktemp -d)
trap 'rm -rf -- "$tmpdir"' EXIT
"$py" "$root/tools/validate_prune_arch_profile.py" "$profiles" "$profile" \
  --output "$tmpdir/architecture-preflight.json"

common="K3_MEMORY_MAX_GIB=100 K3_MAX_SYSTEM_SWAP_GROWTH_MIB=512 K3_DEV=cuda K3_SPINE=int8 K3_DTYPE=fp32 K3_APPROX=0 K3_MOE_TOP_K=16 K3_REQUIRE_RUNTIME_IO=1 K3_REQUIRE_MIN_MEM_AVAILABLE_GIB=48 K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH=1 K3_FAST_MOE=1 K3_FETCH=v2 K3_EXPERT_READ=pread K3_PREAD_NOCACHE=0 K3_PREAD_WORKERS=8 K3_PREAD_MAX_FREE=40 K3_PREAD_DEPTH=2 K3_PREAD_RING=1 K3_PRELOAD=1 K3_PREFETCH=1 K3_EXPERT_PREFETCH=0 K3_PILOT=0 K3_SPEC=0 K3_SPEC_AUDIT=1 K3_UAG_DRAFT=off K3_TEMPLATES=1 K3_TRACE=off K3_PROFILE=0 K3_INT8_KDA_QKV=0 K3_MLA_QUERY_ALIAS=0 K3_CUDA_INT8_DEQUANT=on K3_MOE=cuda K3_CUDA_EXPERT_CACHE_LAYERS=92 K3_CUDA_EXPERT_CACHE_RESERVE=2GiB K3_CUDA_EXPERT_CACHE=0 K3_CUDA_CACHE_TRIM=1 K3_CUDA_T1_FAST=1 K3_CUDA_T1_RECORD_ONCE=0 K3_CUDA_T1_SCRATCH=0 K3_CUDA_DIRECT_PREAD=0 K3_CUDA_UPLOAD_PROFILE=1 K3_CUDA_GROUP_SIZE=4 K3_COMPILE=0 K3_SHORTCONV=auto K3_SHORTCONV_AUTO_MAX_T=1 K3_INT8_LM_HEAD=1 K3_NATIVE_INT8=on K3_INT8_LM_HEAD_MAX_T=1 K3_CUDA_INT8_GEMV_WARPS=1 K3_SPINE_STREAM_NOCACHE=1 K3_SPINE_RESIDENT_GB=0 K3_REQUIRE_SPINE_RESIDENT_LAYERS=0 K3_REQUIRE_SPINE_RESIDENT_BYTES=0 K3_SPINE_PRELOAD_DEPTH=2 K3_CUDA_PREFILL_GROUPED=1 K3_CUDA_PREFILL_GROUP_SIZE=4 K3_CUDA_PREFILL_SLOTS=4 K3_CUDA_PREFILL_COMPLETION_ORDER=0 K3_CUDA_STAGE_SLOTS=2 K3_CUDA_UPLOAD_STREAM=1 K3_PRUNE_MODE=structural K3_PRUNE_ACTIVE_LAYERS=64 K3_PRUNE_MOE_BYPASS_LAYERS=0 K3_PRUNE_SHARED_EXPERTS=2 K3_PRUNE_LAYER_MASK=$mask"

cd "$root"
"$py" tools/bench.py \
  --python "$py" \
  --runner "$root/tools/run_guarded_model.py" \
  --configs "$common" --names chat64-g4-s4 \
  --reps 1 --order fixed \
  --prompt "$prompt" --chat --chat-no-thinking \
  --tokens 32 --warmup-steps 0 --timeout 1800 \
  --expect-token-ids "$expect_ids" --expect-text "$expect_text" \
  --output-dir "$out"

cp "$tmpdir/architecture-preflight.json" "$out/architecture-preflight.json"
jq -n --arg profile "$profile" --arg prompt "$prompt" \
  --arg prompt_sha256 "$(printf '%s\n' "$prompt" | sha256sum | awk '{print $1}')" \
  --arg mask_sha256 "$(jq -er '.mask_sha256' "$tmpdir/architecture-preflight.json")" \
  --argjson expected_ids "$expect_ids" --arg expected_text "$expect_text" \
  '{schema:"deltafin.chat64_grouped_bridge_contract.v1",profile:$profile,
    prompt:$prompt,prompt_sha256:$prompt_sha256,mask_sha256:$mask_sha256,
    expected_completion_token_ids:$expected_ids,expected_completion_text:$expected_text,
    performance:{prefill_grouped:true,group_size:4,slots:4,completion_order:false,
      pread_ring:true,cuda_stage_slots:2,upload_stream:true,upload_profile:true}}' \
  >"$out/bridge-contract.json"
