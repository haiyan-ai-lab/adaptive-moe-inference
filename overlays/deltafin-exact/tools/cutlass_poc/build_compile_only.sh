#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DELTAFIN_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
DEFAULT_CUTLASS_ROOT="$(cd -- "${DELTAFIN_ROOT}/../cutlass-4.5.2" && pwd)"
CUTLASS_ROOT="${CUTLASS_ROOT:-${DEFAULT_CUTLASS_ROOT}}"
NVCC_BIN="${NVCC_BIN:-nvcc}"
CUOBJDUMP_BIN="${CUOBJDUMP_BIN:-cuobjdump}"
ARTIFACT_DIR="${ARTIFACT_DIR:-${SCRIPT_DIR}/artifacts/compile-only-cuda13}"
KEEP_DIR="${ARTIFACT_DIR}/keep"
SOURCE="${SCRIPT_DIR}/blockscaled_sm121a_compile.cu"
ARCH_PROBE_SOURCE="${SCRIPT_DIR}/arch_macro_probe.cu"
OBJECT="${ARTIFACT_DIR}/blockscaled_sm121a_compile.o"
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
  -I"${CUTLASS_ROOT}/include"
  -I"${CUTLASS_ROOT}/tools/util/include"
  -c "${SOURCE}"
  -o "${OBJECT}"
)

ARCH_PROBE_COMMAND=(
  "${NVCC_BIN}"
  -arch=compute_121a
  -code=sm_121a
  -E "${ARCH_PROBE_SOURCE}"
)

{
  printf 'CUTLASS_ROOT=%q\n' "${CUTLASS_ROOT}"
  printf 'CUTLASS_COMMIT=%q\n' "${observed_commit}"
  printf 'NVCC_COMMAND='
  printf '%q ' "${NVCC_COMMAND[@]}"
  printf '\n'
  printf 'ARCH_PROBE_COMMAND='
  printf '%q ' "${ARCH_PROBE_COMMAND[@]}"
  printf '\n'
} >"${ARTIFACT_DIR}/command.txt"

{
  "${NVCC_BIN}" --version
  "${NVCC_BIN}" --list-gpu-code | rg 'sm_121'
  "${NVCC_BIN}" --help | rg "'sm_121a'"
} >"${ARTIFACT_DIR}/versions.txt"

"${ARCH_PROBE_COMMAND[@]}" \
  | rg '^int deltafin_cuda_arch_(value|specific_value|family_value) = 1210;$' \
  | tee "${ARTIFACT_DIR}/arch-macro-proof.txt"
test "$(wc -l <"${ARTIFACT_DIR}/arch-macro-proof.txt")" -eq 3

"${NVCC_COMMAND[@]}" 2>&1 | tee "${ARTIFACT_DIR}/nvcc.log"

mapfile -t ptx_files < <(find "${KEEP_DIR}" -maxdepth 1 -type f -name '*.ptx' -print | sort)
if (( ${#ptx_files[@]} == 0 )); then
  echo "nvcc retained no PTX file; cannot prove sm_121a target" >&2
  exit 3
fi

rg --no-heading -n '^\.target[[:space:]]+sm_121a' "${ptx_files[@]}" \
  | tee "${ARTIFACT_DIR}/ptx-target-proof.txt"
rg --no-heading -n 'deltafin_sm121a_arch_kat' "${ptx_files[@]}" \
  | tee "${ARTIFACT_DIR}/ptx-symbol-proof.txt"

"${CUOBJDUMP_BIN}" --list-elf "${OBJECT}" \
  | tee "${ARTIFACT_DIR}/cuobjdump-list-elf.txt"
"${CUOBJDUMP_BIN}" --dump-resource-usage "${OBJECT}" \
  | tee "${ARTIFACT_DIR}/cuobjdump-resource-usage.txt"

mapfile -t cubin_files < <(find "${KEEP_DIR}" -maxdepth 1 -type f -name '*.cubin' -print | sort)
sha256sum "${SOURCE}" "${ARCH_PROBE_SOURCE}" "${OBJECT}" \
  "${ptx_files[@]}" "${cubin_files[@]}" >"${ARTIFACT_DIR}/sha256.txt"

# Keep compact PTX/cubin evidence; discard nvcc's reproducible 200+ MiB
# preprocessing and cudafe scratch products.
find "${KEEP_DIR}" -mindepth 1 -maxdepth 1 -type f \
  ! -name '*.ptx' ! -name '*.cubin' -delete
printf 'compile-only PASS: %s\n' "${OBJECT}"
printf 'No GPU kernel was executed.\n'
