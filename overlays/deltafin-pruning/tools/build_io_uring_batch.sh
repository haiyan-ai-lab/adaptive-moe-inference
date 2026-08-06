#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CC_BIN="${CC:-gcc}"

"${CC_BIN}" -O3 -Wall -Wextra -std=gnu11 -fPIC -shared \
  "${ROOT}/tools/io_uring_batch.c" \
  -o "${ROOT}/tools/libk3_io_uring.so"

file "${ROOT}/tools/libk3_io_uring.so"
