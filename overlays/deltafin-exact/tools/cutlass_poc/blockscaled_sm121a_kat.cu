/***************************************************************************************************
 * Executable KAT/microbenchmark scaffold for the compile-proven SM121a CUTLASS kernel.
 *
 * This source intentionally includes the compile-only translation unit so both stages instantiate
 * exactly the same CUTLASS 4.5.2 operator. Building this file is safe; runtime GPU work remains
 * blocked unless two explicit command-line gates are supplied.
 **************************************************************************************************/

#include "blockscaled_sm121a_compile.cu"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>

#include "cutlass/util/command_line.h"
#include "cutlass/util/device_memory.h"
#include "cutlass/util/host_tensor.h"
#include "cutlass/util/packed_stride.hpp"
#include "cutlass/util/reference/host/gett.hpp"
#include "cutlass/util/reference/host/tensor_compare.h"
#include "cutlass/util/reference/host/tensor_norm.h"

namespace deltafin::cutlass_poc::kat {

using namespace cute;

using Gemm = deltafin::cutlass_poc::Gemm;
using ElementA = deltafin::cutlass_poc::ElementA;
using ElementB = deltafin::cutlass_poc::ElementB;
using ElementC = deltafin::cutlass_poc::ElementC;
using ElementD = deltafin::cutlass_poc::ElementD;
using ElementAccumulator = deltafin::cutlass_poc::ElementAccumulator;

using StrideA = typename Gemm::GemmKernel::StrideA;
using LayoutA = decltype(cute::make_layout(cute::make_shape(0, 0, 0), StrideA{}));
using LayoutSFA = typename Gemm::GemmKernel::CollectiveMainloop::LayoutSFA;
using StrideB = typename Gemm::GemmKernel::StrideB;
using LayoutB = decltype(cute::make_layout(cute::make_shape(0, 0, 0), StrideB{}));
using LayoutSFB = typename Gemm::GemmKernel::CollectiveMainloop::LayoutSFB;
using StrideC = typename Gemm::GemmKernel::StrideC;
using LayoutC = decltype(cute::make_layout(cute::make_shape(0, 0, 0), StrideC{}));
using StrideD = typename Gemm::GemmKernel::StrideD;
using LayoutD = decltype(cute::make_layout(cute::make_shape(0, 0, 0), StrideD{}));

struct Options {
  bool help = false;
  bool run_gpu_kat = false;
  bool accept_approximate = false;
  int m = 128;
  int n = 128;
  int k = 128;
  int warmups = 3;
  int iterations = 20;

  void parse(int argc, char const** argv) {
    cutlass::CommandLine cmd(argc, argv);
    help = cmd.check_cmd_line_flag("help");
    run_gpu_kat = cmd.check_cmd_line_flag("run-gpu-kat");
    accept_approximate = cmd.check_cmd_line_flag("accept-approximate");
    cmd.get_cmd_line_argument("m", m);
    cmd.get_cmd_line_argument("n", n);
    cmd.get_cmd_line_argument("k", k);
    cmd.get_cmd_line_argument("warmups", warmups);
    cmd.get_cmd_line_argument("iterations", iterations);
  }

  bool valid() const {
    bool dimensions_ok = m > 0 && n > 0 && k > 0 &&
                         m <= 512 && n <= 512 && k <= 512 &&
                         m % 128 == 0 && n % 128 == 0 && k % 128 == 0;
    bool loops_ok = warmups >= 0 && warmups <= 100 &&
                    iterations > 0 && iterations <= 1000;
    return dimensions_ok && loops_ok;
  }

  static void usage(std::ostream& out) {
    out << "CUTLASS SM121a NVFP4 approximate KAT/microbenchmark\n"
        << "Build-only artifact. No CUDA API is called without both safety gates.\n\n"
        << "Future authorized execution:\n"
        << "  blockscaled_sm121a_kat --run-gpu-kat --accept-approximate "
           "--m=128 --n=128 --k=128 --warmups=3 --iterations=20\n\n"
        << "Dimensions must be multiples of 128 and <=512. This operator is not "
           "Deltafin exact math.\n";
  }
};

template <typename T>
auto make_iterator(T* ptr) {
  return cute::recast_ptr<T>(ptr);
}

bool check_cuda(cudaError_t error, char const* operation) {
  if (error == cudaSuccess) {
    return true;
  }
  std::cerr << "CUDA failure at " << operation << ": "
            << cudaGetErrorString(error) << '\n';
  return false;
}

bool check_cutlass(cutlass::Status status, char const* operation) {
  if (status == cutlass::Status::kSuccess) {
    return true;
  }
  std::cerr << "CUTLASS failure at " << operation << ": "
            << cutlassGetStatusString(status) << '\n';
  return false;
}

class Testbed {
 public:
  explicit Testbed(Options const& options) : options_(options) {}

  void initialize() {
    using Sm1xxBlkScaledConfig =
        typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;

    stride_a_ = cutlass::make_cute_packed_stride(
        StrideA{}, {options_.m, options_.k, 1});
    stride_b_ = cutlass::make_cute_packed_stride(
        StrideB{}, {options_.n, options_.k, 1});
    stride_c_ = cutlass::make_cute_packed_stride(
        StrideC{}, {options_.m, options_.n, 1});
    stride_d_ = cutlass::make_cute_packed_stride(
        StrideD{}, {options_.m, options_.n, 1});

    layout_a_ = make_layout(make_shape(options_.m, options_.k, 1), stride_a_);
    layout_b_ = make_layout(make_shape(options_.n, options_.k, 1), stride_b_);
    layout_c_ = make_layout(make_shape(options_.m, options_.n, 1), stride_c_);
    layout_d_ = make_layout(make_shape(options_.m, options_.n, 1), stride_d_);
    layout_sfa_ = Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(
        make_shape(options_.m, options_.n, options_.k, 1));
    layout_sfb_ = Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(
        make_shape(options_.m, options_.n, options_.k, 1));

    block_a_.reset(cutlass::make_Coord(size(layout_a_)));
    block_b_.reset(cutlass::make_Coord(size(layout_b_)));
    block_c_.reset(cutlass::make_Coord(size(layout_c_)));
    block_d_.reset(cutlass::make_Coord(size(layout_d_)));
    block_d_repeat_.reset(cutlass::make_Coord(size(layout_d_)));
    block_reference_d_.reset(cutlass::make_Coord(size(layout_d_)), false);
    block_sfa_.reset(cutlass::make_Coord(size(filter_zeros(layout_sfa_))));
    block_sfb_.reset(cutlass::make_Coord(size(filter_zeros(layout_sfb_))));

    // Every E2M1 nibble appears repeatedly in both operands. Different affine
    // permutations prevent A and B from sharing the same trivial pattern.
    for (std::size_t i = 0; i < block_a_.size(); ++i) {
      block_a_.host_data(i) = ElementA::DataType::bitcast(
          static_cast<std::uint8_t>(i & 0x0f));
    }
    for (std::size_t i = 0; i < block_b_.size(); ++i) {
      block_b_.host_data(i) = ElementB::DataType::bitcast(
          static_cast<std::uint8_t>((i * 5 + 3) & 0x0f));
    }

    // UE4M3 bytes: zero, one, minimum subnormal, maximum finite, then an
    // alternating 0.5/2.0 sequence. 0x7f (NaN) is intentionally excluded.
    constexpr std::uint8_t scale_pattern[] = {
        0x00, 0x38, 0x01, 0x7e, 0x30, 0x40, 0x30, 0x40};
    for (std::size_t i = 0; i < block_sfa_.size(); ++i) {
      block_sfa_.host_data(i) = ElementA::ScaleFactorType::bitcast(
          scale_pattern[i % (sizeof(scale_pattern) / sizeof(scale_pattern[0]))]);
    }
    for (std::size_t i = 0; i < block_sfb_.size(); ++i) {
      block_sfb_.host_data(i) = ElementB::ScaleFactorType::bitcast(
          scale_pattern[(i * 3 + 1) %
                        (sizeof(scale_pattern) / sizeof(scale_pattern[0]))]);
    }
    for (std::size_t i = 0; i < block_c_.size(); ++i) {
      block_c_.host_data(i) = ElementC(
          static_cast<float>(static_cast<int>(i % 7) - 3) / 8.0f);
      block_d_.host_data(i) = ElementD(-7.0f);
      block_d_repeat_.host_data(i) = ElementD(7.0f);
    }

    block_a_.sync_device();
    block_b_.sync_device();
    block_c_.sync_device();
    block_d_.sync_device();
    block_d_repeat_.sync_device();
    block_sfa_.sync_device();
    block_sfb_.sync_device();
  }

  typename Gemm::Arguments arguments(ElementD* output) const {
    return typename Gemm::Arguments{
        cutlass::gemm::GemmUniversalMode::kGemm,
        {options_.m, options_.n, options_.k, 1},
        {block_a_.device_data(), stride_a_,
         block_b_.device_data(), stride_b_,
         block_sfa_.device_data(), layout_sfa_,
         block_sfb_.device_data(), layout_sfb_},
        {{1.0f, 0.0f},
         block_c_.device_data(), stride_c_,
         output, stride_d_}};
  }

  void compute_host_reference() {
    Tensor tensor_a = make_tensor(make_iterator(block_a_.host_data()), layout_a_);
    Tensor tensor_sfa = make_tensor(block_sfa_.host_data(), layout_sfa_);
    Tensor tensor_b = make_tensor(make_iterator(block_b_.host_data()), layout_b_);
    Tensor tensor_sfb = make_tensor(block_sfb_.host_data(), layout_sfb_);

    cutlass::reference::host::GettBlockScalingMainloopParams<
        ElementAccumulator, decltype(tensor_a), decltype(tensor_sfa),
        decltype(tensor_b), decltype(tensor_sfb)>
        mainloop_params{tensor_a, tensor_sfa, tensor_b, tensor_sfb};

    auto tensor_c = make_tensor(make_iterator(block_c_.host_data()), layout_c_);
    auto tensor_d = make_tensor(
        make_iterator(block_reference_d_.host_data()), layout_d_);
    cutlass::reference::host::GettBlockScalingEpilogueParams<
        ElementAccumulator, ElementAccumulator, ElementAccumulator,
        decltype(tensor_c), decltype(tensor_d)>
        epilogue_params{1.0f, 0.0f, tensor_c, tensor_d};

    cutlass::reference::host::Gemm3x(mainloop_params, epilogue_params);
  }

  bool validate() {
    block_d_.sync_host();
    block_d_repeat_.sync_host();
    bool reference_match = cutlass::reference::host::TensorEquals(
        block_reference_d_.host_view(), block_d_.host_view());
    bool repeat_match = std::memcmp(
        block_d_.host_data(), block_d_repeat_.host_data(),
        block_d_.size() * sizeof(ElementD)) == 0;
    bool nonzero =
        cutlass::reference::host::TensorNorm(block_reference_d_.host_view()) > 0 &&
        cutlass::reference::host::TensorNorm(block_d_.host_view()) > 0;
    std::cout << "reference_match=" << reference_match
              << " repeat_match=" << repeat_match
              << " nonzero=" << nonzero << '\n';
    return reference_match && repeat_match && nonzero;
  }

  ElementD* output() { return block_d_.device_data(); }
  ElementD* repeat_output() { return block_d_repeat_.device_data(); }

  std::size_t tensor_device_bytes() const {
    std::size_t a = (block_a_.size() + 1) / 2;
    std::size_t b = (block_b_.size() + 1) / 2;
    std::size_t scales = block_sfa_.size() + block_sfb_.size();
    std::size_t matrices = (block_c_.size() + block_d_.size() +
                            block_d_repeat_.size()) * sizeof(ElementD);
    return a + b + scales + matrices;
  }

 private:
  Options options_;
  StrideA stride_a_{};
  LayoutA layout_a_{};
  LayoutSFA layout_sfa_{};
  StrideB stride_b_{};
  LayoutB layout_b_{};
  LayoutSFB layout_sfb_{};
  StrideC stride_c_{};
  LayoutC layout_c_{};
  StrideD stride_d_{};
  LayoutD layout_d_{};

  cutlass::HostTensor<ElementA::DataType, cutlass::layout::PackedVectorLayout>
      block_a_;
  cutlass::HostTensor<ElementA::ScaleFactorType, cutlass::layout::PackedVectorLayout>
      block_sfa_;
  cutlass::HostTensor<ElementB::DataType, cutlass::layout::PackedVectorLayout>
      block_b_;
  cutlass::HostTensor<ElementB::ScaleFactorType, cutlass::layout::PackedVectorLayout>
      block_sfb_;
  cutlass::HostTensor<ElementC, cutlass::layout::PackedVectorLayout> block_c_;
  cutlass::HostTensor<ElementD, cutlass::layout::PackedVectorLayout> block_d_;
  cutlass::HostTensor<ElementD, cutlass::layout::PackedVectorLayout>
      block_d_repeat_;
  cutlass::HostTensor<ElementD, cutlass::layout::PackedVectorLayout>
      block_reference_d_;
};

bool architecture_kat() {
  std::uint32_t* device_magic = nullptr;
  std::uint32_t host_magic = 0;
  if (!check_cuda(cudaMalloc(&device_magic, sizeof(host_magic)), "cudaMalloc(magic)")) {
    return false;
  }
  deltafin::cutlass_poc::deltafin_sm121a_arch_kat<<<1, 1>>>(device_magic);
  bool ok = check_cuda(cudaGetLastError(), "architecture kernel launch") &&
            check_cuda(cudaMemcpy(&host_magic, device_magic, sizeof(host_magic),
                                  cudaMemcpyDeviceToHost),
                       "cudaMemcpy(magic)");
  bool free_ok = check_cuda(cudaFree(device_magic), "cudaFree(magic)");
  if (!ok || !free_ok || host_magic != 0x121a4502u) {
    std::cerr << "SM121a architecture KAT magic mismatch: 0x" << std::hex
              << host_magic << std::dec << '\n';
    return false;
  }
  return true;
}

int run_gpu_kat(Options const& options) {
  int device = -1;
  cudaDeviceProp properties{};
  if (!check_cuda(cudaGetDevice(&device), "cudaGetDevice") ||
      !check_cuda(cudaGetDeviceProperties(&properties, device),
                  "cudaGetDeviceProperties")) {
    return 2;
  }
  if (properties.major != 12 || properties.minor != 1) {
    std::cerr << "STOP: runtime device is not compute capability 12.1\n";
    return 3;
  }
  if (!architecture_kat()) {
    return 4;
  }

  Testbed testbed(options);
  testbed.initialize();
  testbed.compute_host_reference();

  auto arguments = testbed.arguments(testbed.output());
  auto repeat_arguments = testbed.arguments(testbed.repeat_output());
  Gemm gemm;
  Gemm repeat_gemm;
  std::size_t workspace_size = Gemm::get_workspace_size(arguments);
  cutlass::device_memory::allocation<std::uint8_t> workspace(workspace_size);
  cutlass::device_memory::allocation<std::uint8_t> repeat_workspace(workspace_size);

  if (!check_cutlass(gemm.can_implement(arguments), "can_implement") ||
      !check_cutlass(gemm.initialize(arguments, workspace.get()), "initialize") ||
      !check_cutlass(repeat_gemm.initialize(repeat_arguments, repeat_workspace.get()),
                     "repeat initialize") ||
      !check_cutlass(gemm.run(), "first deterministic run") ||
      !check_cutlass(repeat_gemm.run(), "second deterministic run") ||
      !check_cuda(cudaDeviceSynchronize(), "deterministic synchronize")) {
    return 5;
  }
  if (!testbed.validate()) {
    std::cerr << "STOP: host reference or repeated-output validation failed\n";
    return 6;
  }

  for (int i = 0; i < options.warmups; ++i) {
    if (!check_cutlass(gemm.run(), "warmup")) {
      return 7;
    }
  }
  if (!check_cuda(cudaDeviceSynchronize(), "warmup synchronize")) {
    return 7;
  }

  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  if (!check_cuda(cudaEventCreate(&start), "cudaEventCreate(start)") ||
      !check_cuda(cudaEventCreate(&stop), "cudaEventCreate(stop)") ||
      !check_cuda(cudaEventRecord(start), "cudaEventRecord(start)")) {
    return 8;
  }
  for (int i = 0; i < options.iterations; ++i) {
    if (!check_cutlass(gemm.run(), "timed run")) {
      return 8;
    }
  }
  float elapsed_ms = 0.0f;
  bool timing_ok = check_cuda(cudaEventRecord(stop), "cudaEventRecord(stop)") &&
                   check_cuda(cudaEventSynchronize(stop), "cudaEventSynchronize(stop)") &&
                   check_cuda(cudaEventElapsedTime(&elapsed_ms, start, stop),
                              "cudaEventElapsedTime");
  check_cuda(cudaEventDestroy(start), "cudaEventDestroy(start)");
  check_cuda(cudaEventDestroy(stop), "cudaEventDestroy(stop)");
  if (!timing_ok || !std::isfinite(elapsed_ms) || elapsed_ms <= 0.0f) {
    std::cerr << "STOP: invalid timing result\n";
    return 8;
  }

  double average_ms = static_cast<double>(elapsed_ms) / options.iterations;
  double gflops = (2.0 * options.m * options.n * options.k) /
                  (average_ms * 1.0e6);
  std::cout << std::fixed << std::setprecision(6)
            << "approximate=true cuda_device=\"" << properties.name << "\""
            << " kernel=blockscaled_nvfp4_sm121a cc=12.1 fallback_count=0"
            << " m=" << options.m << " n=" << options.n << " k=" << options.k
            << " warmups=" << options.warmups
            << " iterations=" << options.iterations
            << " average_ms=" << average_ms
            << " gflops=" << gflops
            << " tensor_device_bytes=" << testbed.tensor_device_bytes()
            << " workspace_bytes_each=" << workspace_size << '\n';
  return 0;
}

}  // namespace deltafin::cutlass_poc::kat

int main(int argc, char const** argv) {
  deltafin::cutlass_poc::kat::Options options;
  options.parse(argc, argv);
  if (options.help) {
    deltafin::cutlass_poc::kat::Options::usage(std::cout);
    return 0;
  }
  if (!options.run_gpu_kat || !options.accept_approximate) {
    std::cerr << "GPU execution blocked. Both --run-gpu-kat and "
                 "--accept-approximate are required. No CUDA API was called.\n";
    deltafin::cutlass_poc::kat::Options::usage(std::cerr);
    return 64;
  }
  if (!options.valid()) {
    std::cerr << "Invalid bounded KAT dimensions or loop counts.\n";
    return 65;
  }
  return deltafin::cutlass_poc::kat::run_gpu_kat(options);
}
