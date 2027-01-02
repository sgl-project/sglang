#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/atomic.cuh>
#include <sgl_kernel/cta.cuh>
#include <sgl_kernel/math.cuh>
#include <sgl_kernel/tile.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <cstddef>
#include <cstdint>

namespace sglang {

constexpr size_t kBlockSize = 256;

// each warp will handle 512B data
template <typename T>
__global__ void
per_tensor_absmax_kernel(const T* __restrict__ input, float* __restrict__ output_s, const int64_t num_elements) {
  using namespace device;
  constexpr uint32_t VEC_SIZE = 16 / sizeof(T);

  const int64_t gid = blockIdx.x * blockDim.x + threadIdx.x;

  float max_value = 0.0f;
  if (gid * VEC_SIZE + VEC_SIZE <= num_elements) {
    using vec_t = AlignedVector<T, VEC_SIZE>;
    const auto gmem_in = tile::Memory<vec_t>::thread();
    const auto input_vec = gmem_in.load(input, gid);
#pragma unroll
    for (uint32_t i = 0; i < VEC_SIZE; ++i) {
      const float value = static_cast<float>(input_vec[i]);
      max_value = math::max(max_value, math::abs(value));
    }
  } else if (gid * VEC_SIZE < num_elements) {
    [[unlikely]];  // poorly aligned case, do not optimize
    const auto remainder = num_elements - gid * VEC_SIZE;
    for (uint32_t i = 0; i < remainder; ++i) {
      const float value = static_cast<float>(input[gid * VEC_SIZE + i]);
      max_value = math::max(max_value, math::abs(value));
    }
  }

  // reduce within block and then atomic reduce between blocks
  __shared__ float smem[kWarpThreads];
  cta::reduce_max(max_value, smem);
  if (threadIdx.x == 0) {
    const auto max_value = smem[0];
    atomic::max(output_s, max_value / math::FP8_E4M3_MAX);
  }
}

template <typename T, typename DST_DTYPE>
__global__ void per_tensor_quant_fp8_kernel(
    const T* __restrict__ input,
    DST_DTYPE* __restrict__ output,
    const float* __restrict__ scale,
    const int64_t num_elements) {
  using namespace device;
  constexpr uint32_t VEC_SIZE = 16 / sizeof(T);

  const int64_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  const float scale_val = 1.0f / (*scale);

  if (gid * VEC_SIZE + VEC_SIZE <= num_elements) {
    using input_vec_t = AlignedVector<T, VEC_SIZE>;
    using output_vec_t = AlignedVector<DST_DTYPE, VEC_SIZE>;
    const auto gmem_in = tile::Memory<input_vec_t>::thread();
    const auto gmem_out = tile::Memory<output_vec_t>::thread();
    const auto input_vec = gmem_in.load(input, gid);
    output_vec_t output_vec;
#pragma unroll
    for (uint32_t i = 0; i < VEC_SIZE; ++i) {
      const auto value = static_cast<float>(input_vec[i]) * scale_val;
      // The fp8 cast saturates (SATFINITE); the min only maps NaN to +448.
      output_vec[i] = static_cast<DST_DTYPE>(fminf(value, math::FP8_E4M3_MAX));
    }
    gmem_out.store(output, output_vec, gid);
  } else if (gid * VEC_SIZE < num_elements) {
    [[unlikely]];  // poorly aligned case, do not optimize
    const auto remainder = num_elements - gid * VEC_SIZE;
    for (uint32_t i = 0; i < remainder; ++i) {
      const auto value = static_cast<float>(input[gid * VEC_SIZE + i]) * scale_val;
      output[gid * VEC_SIZE + i] = static_cast<DST_DTYPE>(fminf(value, math::FP8_E4M3_MAX));
    }
  }
}

template <bool kIsStatic, bool kSkipQuant, typename DType>
void per_tensor_quant_fp8_impl(
    tvm::ffi::TensorView input, tvm::ffi::TensorView output_q, tvm::ffi::TensorView output_s) {
  using namespace host;
  static_assert(
      !(kIsStatic && kSkipQuant),
      "kIsStatic+kSkipQuant=no work. Use per_tensor_absmax_fp8 for absmax-only "
      "or per_tensor_quant_fp8<is_static=true> for static-scale quant.");

  constexpr int64_t kVecSize = 16 / sizeof(DType);
  constexpr int64_t kElementsPerBlock = kBlockSize * kVecSize;

  auto device = SymbolicDevice{};
  auto N = SymbolicSize{"num_elements"};
  device.set_options<kDLGPU>();

  TensorMatcher({N}).with_dtype<DType>().with_device(device).ensure_alignment(16).verify(input);
  if constexpr (!kSkipQuant) {
    TensorMatcher({N}).with_dtype<fp8_e4m3_t>().with_device(device).ensure_alignment(kVecSize).verify(output_q);
  }
  TensorMatcher({1}).with_dtype<float>().with_device(device).verify(output_s);

  const auto num_elements = N.unwrap();
  CHECK_HOST(num_elements > 0);

  const auto num_blocks = static_cast<uint32_t>(div_ceil(num_elements, kElementsPerBlock));

  if constexpr (!kIsStatic) {
    LaunchKernel(num_blocks, kBlockSize, device.unwrap())(
        per_tensor_absmax_kernel<DType>,
        static_cast<const DType*>(input.data_ptr()),
        static_cast<float*>(output_s.data_ptr()),
        num_elements);
  }

  if constexpr (!kSkipQuant) {
    LaunchKernel(num_blocks, kBlockSize, device.unwrap())(
        per_tensor_quant_fp8_kernel<DType, fp8_e4m3_t>,
        static_cast<const DType*>(input.data_ptr()),
        static_cast<fp8_e4m3_t*>(output_q.data_ptr()),
        static_cast<const float*>(output_s.data_ptr()),
        num_elements);
  }
}

template <bool kIsStatic, typename DType>
void per_tensor_quant_fp8(tvm::ffi::TensorView input, tvm::ffi::TensorView output_q, tvm::ffi::TensorView output_s) {
  per_tensor_quant_fp8_impl<kIsStatic, /*kSkipQuant=*/false, DType>(input, output_q, output_s);
}

// output_q is statically unused when kSkipQuant=true; reuse output_s as a zero-cost placeholder.
template <typename DType>
void per_tensor_absmax_fp8(tvm::ffi::TensorView input, tvm::ffi::TensorView output_s) {
  per_tensor_quant_fp8_impl<
      /*kIsStatic=*/false,
      /*kSkipQuant=*/true,
      DType>(input, output_s, output_s);
}

}  // namespace sglang
