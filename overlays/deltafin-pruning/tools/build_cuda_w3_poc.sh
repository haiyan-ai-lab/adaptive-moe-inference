#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
nvcc_bin="${NVCC:-/usr/local/cuda/bin/nvcc}"
output="${K3_W3_LIBRARY:-${root}/tools/libk3w3poc.so}"

"${nvcc_bin}" -O3 -std=c++17 -shared -Xcompiler -fPIC \
  -gencode arch=compute_121,code=sm_121 \
  -o "${output}" "${root}/tools/cuda_w3_gemv_poc.cu"

echo "built ${output}"
