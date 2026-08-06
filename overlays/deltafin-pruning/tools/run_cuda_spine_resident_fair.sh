#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${DELTAFIN_PYTHON:-python3}"
output_dir="${1:-}"

if [[ -z "${output_dir}" ]]; then
  echo "usage: $0 OUTPUT_DIR" >&2
  exit 2
fi
if [[ ! -x "${python_bin}" ]]; then
  echo "Deltafin Python is not executable: ${python_bin}" >&2
  exit 2
fi

# Exact oracle measured three times in the immediately preceding baseline
# campaign. Keep it immutable so no caller can weaken the token/text contract.
readonly expect_token_ids='[17374,13,646,606,142957,37092,387,7081,306,17374]'
readonly expect_text=' Paris. The Eiffel Tower is located in Paris'

if systemctl --user is-active --quiet deltafin-verify-tune.service; then
  echo "refusing to overlap deltafin-verify-tune.service" >&2
  exit 3
fi
if pgrep -af '[k]imi_run.py' >/dev/null; then
  echo "refusing to overlap another kimi_run.py" >&2
  exit 3
fi
if pgrep -af "${DELTAFIN_PROTECTED_PROCESS_PATTERN:-a^}" >/dev/null; then
  echo "refusing to overlap protected audio generation" >&2
  exit 4
fi
available_kib="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
minimum_kib=$((48 * 1024 * 1024))
if (( available_kib < minimum_kib )); then
  echo "MemAvailable below 48 GiB: ${available_kib} KiB" >&2
  exit 5
fi

# This matrix deliberately pressures unified memory with clean file pages.
# Refuse unless the enclosing cgroup prevents any runner swap allocation.
cgroup_rel="$(awk -F: '$1 == "0" {print $3}' /proc/self/cgroup)"
swap_max_path="/sys/fs/cgroup${cgroup_rel}/memory.swap.max"
if [[ -z "${cgroup_rel}" || ! -r "${swap_max_path}" ]]; then
  echo "cannot verify cgroup v2 memory.swap.max" >&2
  exit 6
fi
if [[ "$(<"${swap_max_path}")" != "0" ]]; then
  echo "refusing without cgroup memory.swap.max=0: ${swap_max_path}" >&2
  exit 6
fi

# Prevent inherited anonymous spine cache from duplicating the fixed file-page
# resident tier. Expert files remain eligible for Linux page cache.
unset K3_SPINE_CACHE_GB

# Compute the exact file-page plan from the installed tensors. Runtime
# telemetry must match these layer/byte counts, not merely be nonzero.
mapfile -t resident_plan < <("${python_bin}" - "${root}" <<'PY'
import sys

root = sys.argv[1]
sys.path.insert(0, root + "/tools")
import spine_cache

for gb in (16, 24, 32):
    layers, size = spine_cache.resident_tier(
        root + "/k3-resident-int8/tensors",
        "language_model.model.",
        92,
        int(gb * 1e9),
    )
    print(len(layers), size)
PY
)
if (( ${#resident_plan[@]} != 3 )); then
  echo "failed to compute spine resident plans" >&2
  exit 7
fi
read -r resident16_layers resident16_bytes <<< "${resident_plan[0]}"
read -r resident24_layers resident24_bytes <<< "${resident_plan[1]}"
read -r resident32_layers resident32_bytes <<< "${resident_plan[2]}"
for value in \
  "${resident16_layers}" "${resident16_bytes}" \
  "${resident24_layers}" "${resident24_bytes}" \
  "${resident32_layers}" "${resident32_bytes}"; do
  if [[ ! "${value}" =~ ^[0-9]+$ ]]; then
    echo "invalid spine resident plan value: ${value}" >&2
    exit 7
  fi
done

# Exact five-cell spine resident matrix. All 896 routed experts, both shared experts,
# and top-16 routing remain unchanged. Cache 368 gives four slots per each of
# 92 MoE layers. Only stream_nocache/resident_gb changes between cells. The
# prior candidate round produced no >=5% winner, so every sub-5% switch stays off.
common="K3_DEV=cuda K3_SPINE=int8 K3_DTYPE=fp32 K3_APPROX=0 K3_MOE_TOP_K=16 K3_REQUIRE_EXACT_FULL_MOE=1 K3_REQUIRE_RUNTIME_IO=1 K3_REQUIRE_MIN_MEM_AVAILABLE_GIB=16 K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH=1 K3_FAST_MOE=1 K3_FETCH=v2 K3_EXPERT_READ=pread K3_PREAD_NOCACHE=0 K3_PRELOAD=1 K3_PREFETCH=1 K3_EXPERT_PREFETCH=0 K3_PILOT=0 K3_SPEC=0 K3_UAG_DRAFT=off K3_TEMPLATES=1 K3_TRACE=off K3_PROFILE=0 K3_INT8_KDA_QKV=0 K3_MLA_QUERY_ALIAS=0 K3_CUDA_INT8_DEQUANT=off K3_MOE=cuda K3_CUDA_EXPERT_CACHE_LAYERS=92 K3_CUDA_EXPERT_CACHE_RESERVE=2GiB K3_CUDA_EXPERT_CACHE=368 K3_CUDA_CACHE_TRIM=1 K3_CUDA_T1_FAST=1 K3_CUDA_T1_RECORD_ONCE=0 K3_CUDA_T1_SCRATCH=0 K3_CUDA_DIRECT_PREAD=0"
configs=(
  "${common} K3_SPINE_STREAM_NOCACHE=0 K3_SPINE_RESIDENT_GB=0 K3_REQUIRE_SPINE_RESIDENT_LAYERS=0 K3_REQUIRE_SPINE_RESIDENT_BYTES=0"
  "${common} K3_SPINE_STREAM_NOCACHE=1 K3_SPINE_RESIDENT_GB=0 K3_REQUIRE_SPINE_RESIDENT_LAYERS=0 K3_REQUIRE_SPINE_RESIDENT_BYTES=0"
  "${common} K3_SPINE_STREAM_NOCACHE=1 K3_SPINE_RESIDENT_GB=16 K3_REQUIRE_SPINE_RESIDENT_LAYERS=${resident16_layers} K3_REQUIRE_SPINE_RESIDENT_BYTES=${resident16_bytes}"
  "${common} K3_SPINE_STREAM_NOCACHE=1 K3_SPINE_RESIDENT_GB=24 K3_REQUIRE_SPINE_RESIDENT_LAYERS=${resident24_layers} K3_REQUIRE_SPINE_RESIDENT_BYTES=${resident24_bytes}"
  "${common} K3_SPINE_STREAM_NOCACHE=1 K3_SPINE_RESIDENT_GB=32 K3_REQUIRE_SPINE_RESIDENT_LAYERS=${resident32_layers} K3_REQUIRE_SPINE_RESIDENT_BYTES=${resident32_bytes}"
)

# I/O evidence rule: /proc/<pid>/io read_bytes approximates physical storage
# reads. rchar counts logical syscall bytes and must never be reported as
# physical disk reads. bench/runtime telemetry records them as separate fields.
echo "I/O rule: use read_bytes for physical-read approximation; rchar is logical I/O only" >&2

exec "${python_bin}" "${root}/tools/bench.py" \
  --python "${python_bin}" \
  --runner "${root}/tools/kimi_run.py" \
  --configs "${configs[@]}" \
  --names spine-a-pagecache spine-b-stream-nocache spine-c-resident16 spine-d-resident24 spine-e-resident32 \
  --order rotate \
  --reps 3 \
  --tokens 10 \
  --warmup-steps 2 \
  --timeout 1800 \
  --expect-token-ids "${expect_token_ids}" \
  --expect-text "${expect_text}" \
  --output-dir "${output_dir}"
