/***************************************************************************************************
 * Compile-only CUTLASS SM121a block-scaled probe.
 *
 * Kernel configuration is reduced from CUTLASS 4.5.2 example
 * examples/79_blackwell_geforce_gemm/79a_blackwell_geforce_nvfp4_bf16_gemm.cu
 * (NVIDIA BSD-3-Clause). This file is scaffolding only: it is not connected to
 * Deltafin runtime or model math, and its functions are not executed by the
 * compile-only verification script.
 **************************************************************************************************/

#include <cstddef>
#include <cstdint>

#include <cuda_runtime_api.h>

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"

#if !defined(CUTLASS_ARCH_MMA_SM121_SUPPORTED)
#error "CUTLASS headers do not advertise SM121 support for this CUDA compiler"
#endif

// The device pass must be feature-specific SM121a. A plain sm_121 or another
// architecture must fail compilation instead of producing misleading evidence.
#if defined(__CUDA_ARCH__)
#if __CUDA_ARCH__ != 1210
#error "compile probe requires __CUDA_ARCH__ == 1210"
#endif
#if !defined(__CUDA_ARCH_SPECIFIC__) || __CUDA_ARCH_SPECIFIC__ != 1210
#error "compile probe requires the sm_121a feature set"
#endif
#if !defined(CUTLASS_ARCH_MMA_SM121A_ENABLED)
#error "CUTLASS did not enable its SM121a MMA path"
#endif
#endif

namespace deltafin::cutlass_poc {

using namespace cute;

// Matches CUTLASS 4.5.2 example 79a. ArchTag remains Sm120 because CUTLASS
// exposes SM120 as the minimum architecture tag for this SM120/SM121 kernel
// family; nvcc's feature-specific -arch=sm_121a selects the device target.
using ElementA = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using ElementB = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using ElementC = cutlass::bfloat16_t;
using ElementD = cutlass::bfloat16_t;
using ElementAccumulator = float;

using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutC = cutlass::layout::RowMajor;
using LayoutD = cutlass::layout::RowMajor;

constexpr int AlignmentA = 32;
constexpr int AlignmentB = 32;
constexpr int AlignmentC = 128 / cutlass::sizeof_bits<ElementC>::value;
constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;

using ArchTag = cutlass::arch::Sm120;
using OperatorClass = cutlass::arch::OpClassBlockScaledTensorOp;
using ThreadBlockShape = Shape<_128, _128, _128>;
using ClusterShape = Shape<_1, _1, _1>;

using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    ArchTag,
    OperatorClass,
    ThreadBlockShape,
    ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto,
    ElementAccumulator,
    ElementAccumulator,
    ElementC,
    LayoutC,
    AlignmentC,
    ElementD,
    LayoutD,
    AlignmentD,
    cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;

using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    ArchTag,
    OperatorClass,
    ElementA,
    LayoutA,
    AlignmentA,
    ElementB,
    LayoutB,
    AlignmentB,
    ElementAccumulator,
    ThreadBlockShape,
    ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<
        static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
    cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;

using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
    Shape<int, int, int, int>,
    CollectiveMainloop,
    CollectiveEpilogue,
    void>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

// ElementA/B are builder descriptor wrappers, not stored scalar values. Check
// their packed data and scale-factor types explicitly.
static_assert(cutlass::sizeof_bits<typename ElementA::DataType>::value == 4);
static_assert(cutlass::sizeof_bits<typename ElementB::DataType>::value == 4);
static_assert(cutlass::sizeof_bits<typename ElementA::ScaleFactorType>::value == 8);
static_assert(cutlass::sizeof_bits<typename ElementB::ScaleFactorType>::value == 8);
static_assert(cutlass::sizeof_bits<ElementAccumulator>::value == 32);
static_assert(GemmKernel::ArchTag::kMinComputeCapability == 120);
static_assert(GemmKernel::SharedStorageSize > 0);

// Future runtime KAT can launch this first. Its presence in retained PTX proves
// that nvcc performed a device pass with the SM121a feature macros enabled.
extern "C" __global__ void deltafin_sm121a_arch_kat(std::uint32_t* output) {
  if (blockIdx.x == 0 && threadIdx.x == 0 && output != nullptr) {
    output[0] = 0x121a4502u;
  }
}

// Compile-only launch wrapper. Merely compiling this function forces the
// block-scaled GemmUniversal adapter and its device kernel to instantiate.
// The verification stage never calls it and therefore never touches a GPU.
extern "C" cutlass::Status deltafin_sm121a_blockscaled_compile_probe(
    Gemm::Arguments const* arguments,
    void* workspace,
    cudaStream_t stream) {
  if (arguments == nullptr) {
    return cutlass::Status::kErrorInvalidProblem;
  }
  Gemm operation;
  return operation(*arguments, workspace, stream);
}

extern "C" std::size_t deltafin_sm121a_blockscaled_workspace_size(
    Gemm::Arguments const* arguments) {
  return arguments == nullptr ? 0 : Gemm::get_workspace_size(*arguments);
}

}  // namespace deltafin::cutlass_poc
