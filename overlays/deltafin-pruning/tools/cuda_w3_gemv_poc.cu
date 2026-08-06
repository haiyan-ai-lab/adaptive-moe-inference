#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>

namespace {

thread_local char last_error[512] = "ok";

void set_error(const char* where, cudaError_t error) {
    std::snprintf(last_error, sizeof(last_error), "%s: %s", where,
                  cudaGetErrorString(error));
}

__inline__ __device__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

__global__ void w3_gemv_kernel(const unsigned char* __restrict__ packed,
                               const __half* __restrict__ scales,
                               const float* __restrict__ input,
                               float* __restrict__ output,
                               int rows,
                               int columns,
                               int group_size) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int blocks_per_row = columns / 8;
    const int groups_per_row = columns / group_size;
    const unsigned char* row_codes = packed +
        static_cast<long long>(row) * blocks_per_row * 3;
    const __half* row_scales = scales +
        static_cast<long long>(row) * groups_per_row;

    float partial = 0.0f;
    for (int block = threadIdx.x; block < blocks_per_row; block += blockDim.x) {
        const unsigned char* source = row_codes + block * 3;
        const unsigned int word = static_cast<unsigned int>(source[0]) |
            (static_cast<unsigned int>(source[1]) << 8) |
            (static_cast<unsigned int>(source[2]) << 16);
        const int first_column = block * 8;
        const float scale = __half2float(row_scales[first_column / group_size]);
#pragma unroll
        for (int lane = 0; lane < 8; ++lane) {
            const int code = static_cast<int>((word >> (3 * lane)) & 7u) - 3;
            partial = fmaf(static_cast<float>(code) * scale,
                           input[first_column + lane], partial);
        }
    }

    partial = warp_sum(partial);
    __shared__ float warp_totals[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_totals[warp] = partial;
    __syncthreads();
    if (warp == 0) {
        float total = lane < (blockDim.x >> 5) ? warp_totals[lane] : 0.0f;
        total = warp_sum(total);
        if (lane == 0) output[row] = total;
    }
}

__global__ void w3_gate_up_kernel(
        const unsigned char* __restrict__ w1_packed,
        const __half* __restrict__ w1_scales,
        const unsigned char* __restrict__ w3_packed,
        const __half* __restrict__ w3_scales,
        const float* __restrict__ input,
        float* __restrict__ gated,
        int rows,
        int columns,
        int group_size) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int blocks_per_row = columns / 8;
    const int groups_per_row = columns / group_size;
    const long long code_offset =
        static_cast<long long>(row) * blocks_per_row * 3;
    const long long scale_offset =
        static_cast<long long>(row) * groups_per_row;
    const unsigned char* row_w1 = w1_packed + code_offset;
    const unsigned char* row_w3 = w3_packed + code_offset;
    const __half* row_s1 = w1_scales + scale_offset;
    const __half* row_s3 = w3_scales + scale_offset;

    float gate = 0.0f;
    float up = 0.0f;
    for (int block = threadIdx.x; block < blocks_per_row; block += blockDim.x) {
        const unsigned char* source1 = row_w1 + block * 3;
        const unsigned char* source3 = row_w3 + block * 3;
        const unsigned int word1 = static_cast<unsigned int>(source1[0]) |
            (static_cast<unsigned int>(source1[1]) << 8) |
            (static_cast<unsigned int>(source1[2]) << 16);
        const unsigned int word3 = static_cast<unsigned int>(source3[0]) |
            (static_cast<unsigned int>(source3[1]) << 8) |
            (static_cast<unsigned int>(source3[2]) << 16);
        const int first_column = block * 8;
        const int scale_index = first_column / group_size;
        const float scale1 = __half2float(row_s1[scale_index]);
        const float scale3 = __half2float(row_s3[scale_index]);
#pragma unroll
        for (int lane = 0; lane < 8; ++lane) {
            const float activation = input[first_column + lane];
            const int code1 = static_cast<int>((word1 >> (3 * lane)) & 7u) - 3;
            const int code3 = static_cast<int>((word3 >> (3 * lane)) & 7u) - 3;
            gate = fmaf(static_cast<float>(code1) * scale1, activation, gate);
            up = fmaf(static_cast<float>(code3) * scale3, activation, up);
        }
    }

    gate = warp_sum(gate);
    up = warp_sum(up);
    __shared__ float gate_totals[8];
    __shared__ float up_totals[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        gate_totals[warp] = gate;
        up_totals[warp] = up;
    }
    __syncthreads();
    if (warp == 0) {
        float gate_total = lane < (blockDim.x >> 5) ? gate_totals[lane] : 0.0f;
        float up_total = lane < (blockDim.x >> 5) ? up_totals[lane] : 0.0f;
        gate_total = warp_sum(gate_total);
        up_total = warp_sum(up_total);
        if (lane == 0) {
            const float silu = gate_total / (1.0f + expf(-gate_total));
            gated[row] = silu * up_total;
        }
    }
}

}  // namespace

extern "C" const char* k3_cuda_w3_last_error() { return last_error; }

extern "C" int k3_cuda_w3_gemv(const void* packed,
                                const void* scales,
                                const void* input,
                                void* output,
                                int rows,
                                int columns,
                                int group_size,
                                void* stream_ptr) {
    if (!packed || !scales || !input || !output) {
        std::snprintf(last_error, sizeof(last_error), "null W3 GEMV pointer");
        return 1;
    }
    if (rows <= 0 || columns <= 0 || columns % 8 ||
        group_size <= 0 || columns % group_size) {
        std::snprintf(last_error, sizeof(last_error), "invalid W3 GEMV shape");
        return 2;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    w3_gemv_kernel<<<rows, 256, 0, stream>>>(
        static_cast<const unsigned char*>(packed),
        static_cast<const __half*>(scales),
        static_cast<const float*>(input),
        static_cast<float*>(output), rows, columns, group_size);
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        set_error("W3 GEMV launch", error);
        return 3;
    }
    std::strncpy(last_error, "ok", sizeof(last_error));
    return 0;
}

extern "C" int k3_cuda_w3_expert(const void* w1_packed,
                                  const void* w1_scales,
                                  const void* w2_packed,
                                  const void* w2_scales,
                                  const void* w3_packed,
                                  const void* w3_scales,
                                  const void* input,
                                  void* gated_scratch,
                                  void* output,
                                  int group_size,
                                  void* stream_ptr) {
    if (!w1_packed || !w1_scales || !w2_packed || !w2_scales ||
        !w3_packed || !w3_scales || !input || !gated_scratch || !output) {
        std::snprintf(last_error, sizeof(last_error), "null W3 expert pointer");
        return 4;
    }
    constexpr int hidden = 3584;
    constexpr int intermediate = 3072;
    if (group_size <= 0 || hidden % group_size ||
        intermediate % group_size) {
        std::snprintf(last_error, sizeof(last_error), "invalid W3 expert group");
        return 5;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    w3_gate_up_kernel<<<intermediate, 256, 0, stream>>>(
        static_cast<const unsigned char*>(w1_packed),
        static_cast<const __half*>(w1_scales),
        static_cast<const unsigned char*>(w3_packed),
        static_cast<const __half*>(w3_scales),
        static_cast<const float*>(input),
        static_cast<float*>(gated_scratch),
        intermediate, hidden, group_size);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        set_error("W3 expert gate/up launch", error);
        return 6;
    }
    w3_gemv_kernel<<<hidden, 256, 0, stream>>>(
        static_cast<const unsigned char*>(w2_packed),
        static_cast<const __half*>(w2_scales),
        static_cast<const float*>(gated_scratch),
        static_cast<float*>(output),
        hidden, intermediate, group_size);
    error = cudaGetLastError();
    if (error != cudaSuccess) {
        set_error("W3 expert down launch", error);
        return 7;
    }
    std::strncpy(last_error, "ok", sizeof(last_error));
    return 0;
}
