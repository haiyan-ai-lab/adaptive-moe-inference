#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DELTAFIN_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
DEFAULT_CUTLASS_ROOT="$(cd -- "${DELTAFIN_ROOT}/../cutlass-4.5.2" && pwd)"
CUTLASS_ROOT="${CUTLASS_ROOT:-${DEFAULT_CUTLASS_ROOT}}"
NVCC_BIN="${NVCC_BIN:-nvcc}"
CUOBJDUMP_BIN="${CUOBJDUMP_BIN:-cuobjdump}"
ARTIFACT_DIR="${ARTIFACT_DIR:-${SCRIPT_DIR}/artifacts/kat-build-cuda13}"
KEEP_DIR="${ARTIFACT_DIR}/keep"
SOURCE="${SCRIPT_DIR}/blockscaled_sm121a_kat.cu"
BINARY="${ARTIFACT_DIR}/blockscaled_sm121a_kat"
EXPECTED_CUTLASS_COMMIT="db1c288993354c88e551c40c19a8fb93a774a241"

mkdir -p "${KEEP_DIR}"
find "${KEEP_DIR}" -mindepth 1 -maxdepth 1 -type f -delete

observed_commit="$(git -C "${CUTLASS_ROOT}" rev-parse HEAD)"
if [[ "${observed_commit}" != "${EXPECTED_CUTLASS_COMMIT}" ]]; then
  echo "CUTLASS commit mismatch: ${observed_commit}" >&2
  echo "expected: ${EXPECTED_CUTLASS_COMMIT}" >&2
  exit 2
fi

NVCC_COMMAND=(
  "${NVCC_BIN}"
  -std=c++17
  -O2
  -arch=compute_121a
  -code=sm_121a
  --expt-relaxed-constexpr
  --expt-extended-lambda
  --display-error-number
  --generate-line-info
  --keep
  --keep-dir "${KEEP_DIR}"
  --threads 1
  -Xptxas=-v
  -I"${SCRIPT_DIR}"
  -I"${CUTLASS_ROOT}/include"
  -I"${CUTLASS_ROOT}/tools/util/include"
  "${SOURCE}"
  -o "${BINARY}"
)

FUTURE_RUN_COMMAND=(
  "${BINARY}"
  --run-gpu-kat
  --accept-approximate
  --m=128
  --n=128
  --k=128
  --warmups=3
  --iterations=20
)

{
  printf 'CUTLASS_ROOT=%q\n' "${CUTLASS_ROOT}"
  printf 'CUTLASS_COMMIT=%q\n' "${observed_commit}"
  printf 'NVCC_COMMAND='
  printf '%q ' "${NVCC_COMMAND[@]}"
  printf '\n'
  printf 'FUTURE_RUN_COMMAND='
  printf '%q ' "${FUTURE_RUN_COMMAND[@]}"
  printf '\n'
} >"${ARTIFACT_DIR}/command.txt"

{
  "${NVCC_BIN}" --version
  "${NVCC_BIN}" --help | rg "'sm_121a'"
} >"${ARTIFACT_DIR}/versions.txt"

"${NVCC_COMMAND[@]}" 2>&1 | tee "${ARTIFACT_DIR}/nvcc.log"

mapfile -t ptx_files < <(find "${KEEP_DIR}" -maxdepth 1 -type f -name '*.ptx' -print | sort)
mapfile -t cubin_files < <(find "${KEEP_DIR}" -maxdepth 1 -type f -name '*.cubin' -print | sort)
if (( ${#ptx_files[@]} == 0 || ${#cubin_files[@]} == 0 )); then
  echo "nvcc retained no PTX/cubin; cannot prove executable target" >&2
  exit 3
fi

rg --no-heading -n '^\.target[[:space:]]+sm_121a' "${ptx_files[@]}" \
  | tee "${ARTIFACT_DIR}/ptx-target-proof.txt"
rg --no-heading -n 'deltafin_sm121a_arch_kat|cutlass.*device_kernel' "${ptx_files[@]}" \
  | tee "${ARTIFACT_DIR}/ptx-kernel-proof.txt"

"${CUOBJDUMP_BIN}" --list-elf "${BINARY}" \
  | tee "${ARTIFACT_DIR}/cuobjdump-list-elf.txt"
"${CUOBJDUMP_BIN}" --dump-resource-usage "${BINARY}" \
  | tee "${ARTIFACT_DIR}/cuobjdump-resource-usage.txt"
nm -C "${BINARY}" \
  | rg ' main$|run_gpu_kat|compute_host_reference|validate\(\)' \
  | tee "${ARTIFACT_DIR}/host-symbol-proof.txt"
readelf -h "${BINARY}" >"${ARTIFACT_DIR}/readelf-header.txt"
readelf -d "${BINARY}" >"${ARTIFACT_DIR}/readelf-dynamic.txt"

sha256sum "${SOURCE}" "${SCRIPT_DIR}/blockscaled_sm121a_compile.cu" \
  "${BINARY}" "${ptx_files[@]}" "${cubin_files[@]}" \
  >"${ARTIFACT_DIR}/sha256.txt"

find "${KEEP_DIR}" -mindepth 1 -maxdepth 1 -type f \
  ! -name '*.ptx' ! -name '*.cubin' -delete
printf 'KAT build-only PASS: %s\n' "${BINARY}"
printf 'Executable was not run; no CUDA API or GPU kernel was invoked.\n'
