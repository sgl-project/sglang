#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>  // For device::AlignedVector

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace sglang {

namespace timestep_embedding {

constexpr int kVec = 4;  // 16B float vector store
constexpr int64_t kOutAlign = alignof(device::AlignedVector<float, kVec>);

template <bool kFlipSinToCos, typename TIn>
__global__ void timestep_embedding_kernel(
    const TIn* __restrict__ t_ptr,
    float* __restrict__ output_ptr,
    int dim,
    float neg_log_max_period,
    float scale,
    int batch_size) {
  using Vec = device::AlignedVector<float, kVec>;

  int row_idx = static_cast<int>(blockIdx.x * blockDim.y + threadIdx.y);
  if (row_idx >= batch_size) {
    return;
  }

  float t_val = device::cast<float>(t_ptr[row_idx]);
  float* output_batch_base_ptr = output_ptr + row_idx * dim;

  int half_dim = dim / 2;
  int thread_offset = static_cast<int>(threadIdx.x);
  while (thread_offset * kVec < half_dim) {
    // !flip: output is [sin | cos]; flip: output is [cos | sin].
    float* cos_dst;
    float* sin_dst;
    if constexpr (!kFlipSinToCos) {
      sin_dst = output_batch_base_ptr + thread_offset * kVec;
      cos_dst = output_batch_base_ptr + half_dim + thread_offset * kVec;
    } else {
      cos_dst = output_batch_base_ptr + thread_offset * kVec;
      sin_dst = output_batch_base_ptr + half_dim + thread_offset * kVec;
    }

    Vec cos_vec;
    Vec sin_vec;
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      const float angle =
          scale * t_val * device::math::exp(neg_log_max_period * __int2float_rn(thread_offset * kVec + i));
      cos_vec[i] = device::math::cos(angle);
      sin_vec[i] = device::math::sin(angle);
    }
    cos_vec.store(cos_dst);
    sin_vec.store(sin_dst);

    thread_offset += static_cast<int>(blockDim.x);
  }
}

template <typename TIn>
void timestep_embedding(
    tvm::ffi::TensorView input,
    tvm::ffi::TensorView output,
    bool flip_sin_to_cos,
    float downscale_freq_shift,
    float scale,
    int32_t max_period) {
  using namespace host;

  auto B = SymbolicSize{"batch_size"};
  auto D = SymbolicSize{"dim"};
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();

  TensorMatcher({B}).with_dtype<TIn>().with_device(device).verify(input);
  TensorMatcher({B, D}).with_dtype<float>().with_device(device).ensure_alignment(kOutAlign).verify(output);

  const auto batch_size = static_cast<int>(B.unwrap());
  const auto dim = static_cast<int>(D.unwrap());
  CHECK_HOST(batch_size > 0) << batch_size;
  CHECK_HOST(dim > 0 && dim % (2 * kVec) == 0) << dim;

  const auto half_dim = dim / 2;
  constexpr int kMaxThreadsPerBlock = 1024;
  constexpr int kMinThreadsPerBlock = 128;

  const auto num_threads_per_row = std::min(kMaxThreadsPerBlock, half_dim / kVec);
  const auto num_rows = div_ceil(kMinThreadsPerBlock, num_threads_per_row);

  const dim3 grid(div_ceil(batch_size, num_rows));
  const dim3 block(num_threads_per_row, num_rows);

  const auto neg_log_max_period =
      std::log(static_cast<float>(max_period)) * (-1.0f) / (static_cast<float>(half_dim) - downscale_freq_shift);
  const auto dev = device.unwrap();

  if (flip_sin_to_cos) {
    LaunchKernel(grid, block, dev)(
        timestep_embedding_kernel<true, TIn>,
        static_cast<const TIn*>(input.data_ptr()),
        static_cast<float*>(output.data_ptr()),
        dim,
        neg_log_max_period,
        scale,
        batch_size);
  } else {
    LaunchKernel(grid, block, dev)(
        timestep_embedding_kernel<false, TIn>,
        static_cast<const TIn*>(input.data_ptr()),
        static_cast<float*>(output.data_ptr()),
        dim,
        neg_log_max_period,
        scale,
        batch_size);
  }
}

}  // namespace timestep_embedding

}  // namespace sglang
