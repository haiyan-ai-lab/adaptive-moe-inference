# CUTLASS SM121a block-scaled compile/KAT scaffold

Scope: isolated compile proof only. Nothing here is imported by Deltafin, and
the build script never executes a CUDA kernel.

## Provenance

- CUTLASS: `${CUTLASS_ROOT}`
- Required commit: `db1c288993354c88e551c40c19a8fb93a774a241`
- Reduced from official CUTLASS 4.5.2 example
  `examples/79_blackwell_geforce_gemm/79a_blackwell_geforce_nvfp4_bf16_gemm.cu`
- Target: feature-specific `sm_121a`, not plain `sm_121`

The source instantiates CUTLASS `OpClassBlockScaledTensorOp` with NVFP4 E2M1
inputs, FP32 accumulation, BF16 output, a 128x128x128 tile, and 1x1x1 cluster.
It also contains a small architecture-probe kernel. Device preprocessing fails
unless CUDA exposes `__CUDA_ARCH__ == 1210`,
`__CUDA_ARCH_SPECIFIC__ == 1210`, and CUTLASS enables
`CUTLASS_ARCH_MMA_SM121A_ENABLED`.

CUDA 13.0.88 on this SBSA host accepts the `-arch=sm_121a` shorthand but omits
its architecture-specific preprocessor marker. The compile script therefore
uses NVIDIA's equivalent explicit pair `-arch=compute_121a -code=sm_121a`.
This both selects SM121a features during compilation and emits real SM121a
device code; `arch-macro-proof.txt` and retained PTX verify both halves.

## Compile-only command

```bash
cd ${DELTAFIN_ROOT}
tools/cutlass_poc/build_compile_only.sh
```

Optional isolated overrides:

```bash
CUTLASS_ROOT=/path/to/cutlass \
NVCC_BIN=/path/to/nvcc \
CUOBJDUMP_BIN=/path/to/cuobjdump \
ARTIFACT_DIR=/absolute/evidence/path \
tools/cutlass_poc/build_compile_only.sh
```

Evidence is written below `artifacts/compile-only-cuda13/`:

- `command.txt`: exact compiler command and CUTLASS commit
- `versions.txt`: nvcc version and supported SM121 codes
- `arch-macro-proof.txt`: `ARCH`, `SPECIFIC`, and `FAMILY` all resolve to 1210
- `nvcc.log`: compiler and ptxas output
- `ptx-target-proof.txt`: retained PTX `.target sm_121a`
- `ptx-symbol-proof.txt`: architecture-probe symbol in retained PTX
- `cuobjdump-*.txt`: embedded code object and resource evidence
- `sha256.txt`: source and object hashes
- `keep/*.ptx`, `keep/*.cubin`: compact retained device-code evidence; large
  reproducible nvcc scratch products are removed after verification

Passing compilation proves CUDA 13.0 can parse and instantiate this CUTLASS
4.5.2 block-scaled kernel for feature-specific SM121a. It does not prove GB10
runtime support, numerical quality, throughput, or Deltafin compatibility.

## Exactness boundary

This scaffold is approximate research only. Kimi K3's current exact CUDA path
consumes original MXFP4 weights with UE8M0-per-32 scales and FP32 activations.
CUTLASS NVFP4 block-scaled Tensor Core GEMM requires low-precision activation
encoding and uses a different reduction tree. FP32 accumulation does not make
that path arithmetic-exact.

No Deltafin runtime or math file should use this operator until a separate GPU
KAT implements `kat_contract.json`, reports the approximation, and the user
explicitly authorizes runtime execution.

## Executable KAT build — do not run yet

`blockscaled_sm121a_kat.cu` directly includes the compile-proven translation
unit, so it instantiates the same official block-scaled NVFP4 kernel. Build:

```bash
cd ${DELTAFIN_ROOT}
tools/cutlass_poc/build_kat_only.sh
```

Build script only calls compiler, `cuobjdump`, `nm`, and `readelf`. It
does not execute the result. Future execution is blocked unless both
`--run-gpu-kat` and `--accept-approximate` are present.

Future authorized command, not run during build-only stage:

```bash
tools/cutlass_poc/artifacts/kat-build-cuda13/blockscaled_sm121a_kat \
  --run-gpu-kat --accept-approximate \
  --m=128 --n=128 --k=128 --warmups=3 --iterations=20
```

KAT data covers all 16 E2M1 encodings in each input. Scale patterns cover zero,
one, minimum subnormal, maximum finite, and alternating 0.5/2.0 bytes. Checks:

- SM121a magic kernel returns `0x121a4502`
- CUTLASS result equals independent host `Gemm3x` FP32-accumulation reference
- two separate output/workspace runs produce identical BF16 results
- CUDA-event warmup and repeated timing report average milliseconds/GFLOP/s

Default 128x128x128 data allocation estimate: about 116 KiB device tensor
storage plus two CUTLASS workspaces and CUDA runtime overhead. Compile evidence
reports exact register/shared-memory/spill use. Runtime prints actual workspace
size. Dimensions are bounded to multiples of 128 and at most 512; warmups are
bounded to 100 and timed iterations to 1000.

Stop immediately on wrong device capability, SM121a magic mismatch,
`can_implement` failure, CUDA/CUTLASS error, reference mismatch, repeat mismatch,
non-finite timing, OOM, swap growth, protected workload activity, or any attempt to
interpret this approximate operator as Deltafin exact output. No integration or
performance recommendation follows from build success alone.
