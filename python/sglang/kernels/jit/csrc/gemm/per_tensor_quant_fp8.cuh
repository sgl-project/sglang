#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/atomic.cuh>
#include <sgl_kernel/cta.cuh>
#include <sgl_kernel/math.cuh>
#include <sgl_kernel/tile.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace sglang {

constexpr size_t kBlockSize = 256;
constexpr float kMinPositiveScale = 0x1p-149f;
static_assert(kMinPositiveScale > 0.0f);

// each warp will handle 512B data
template <typename T>
__global__ void
per_tensor_absmax_kernel(const T* __restrict__ input, float* __restrict__ output_s, const int64_t num_elements) {
  using namespace device;
  constexpr uint32_t VEC_SIZE = 16 / sizeof(T);

  const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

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
    [[unlikely]];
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
    if (max_value > 0.0f) {
      // Clamp positive scale to fp32 denorm_min so subnormal inputs do not underflow to 0.
      const float scale = math::max(max_value / math::FP8_E4M3_MAX, kMinPositiveScale);
      atomic::max(output_s, scale);
    }
  }
}

// Lifts all IEEE-754 fp32 subnormals (>= 2^-149) above FLT_MIN (2^-126) without mantissa rounding.
constexpr float kSubnormalPrescale = 0x1p32f;

template <typename T, typename DST_DTYPE, bool kPrescale>
SGL_DEVICE DST_DTYPE quantize_fp8_element(const T raw_value, const float scale_val) {
  using namespace device;
  float value = static_cast<float>(raw_value);
  if constexpr (kPrescale) {
    // Preserve the quotient's sign for zero inputs, including when the scale is zero.
    value = (value == 0.0f) ? (value * copysignf(1.0f, scale_val)) : __fdiv_rn(value * kSubnormalPrescale, scale_val);
  } else {
    value *= scale_val;
  }
  // Clamp values above +448 and map NaN to +448. The FP8 cast saturates negative overflow.
  return static_cast<DST_DTYPE>(fminf(value, math::FP8_E4M3_MAX));
}

template <typename T, typename DST_DTYPE, bool kPrescale>
SGL_DEVICE void per_tensor_quant_fp8_apply(
    const T* __restrict__ input,
    DST_DTYPE* __restrict__ output,
    const float scale_val,
    const int64_t gid,
    const int64_t num_elements) {
  using namespace device;
  constexpr uint32_t VEC_SIZE = 16 / sizeof(T);

  if (gid * VEC_SIZE + VEC_SIZE <= num_elements) {
    using input_vec_t = AlignedVector<T, VEC_SIZE>;
    using output_vec_t = AlignedVector<DST_DTYPE, VEC_SIZE>;
    const auto gmem_in = tile::Memory<input_vec_t>::thread();
    const auto gmem_out = tile::Memory<output_vec_t>::thread();
    const auto input_vec = gmem_in.load(input, gid);
    output_vec_t output_vec;
#pragma unroll
    for (uint32_t i = 0; i < VEC_SIZE; ++i) {
      output_vec[i] = quantize_fp8_element<T, DST_DTYPE, kPrescale>(input_vec[i], scale_val);
    }
    gmem_out.store(output, output_vec, gid);
  } else if (gid * VEC_SIZE < num_elements) {
    [[unlikely]];
    const auto remainder = num_elements - gid * VEC_SIZE;
    for (uint32_t i = 0; i < remainder; ++i) {
      output[gid * VEC_SIZE + i] = quantize_fp8_element<T, DST_DTYPE, kPrescale>(input[gid * VEC_SIZE + i], scale_val);
    }
  }
}

template <typename T, typename DST_DTYPE>
__global__ void per_tensor_quant_fp8_kernel(
    const T* __restrict__ input,
    DST_DTYPE* __restrict__ output,
    const float* __restrict__ scale,
    const int64_t num_elements) {
  const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const float s = *scale;
  const float scale_val = 1.0f / s;
  if (!isinf(scale_val)) [[likely]] {
    per_tensor_quant_fp8_apply<T, DST_DTYPE, false>(input, output, scale_val, gid, num_elements);
  } else {
    // Divide the prescaled operands directly when the reciprocal would overflow or the scale is zero.
    const float scaled_s = s * kSubnormalPrescale;
    per_tensor_quant_fp8_apply<T, DST_DTYPE, true>(input, output, scaled_s, gid, num_elements);
  }
}

template <typename T>
constexpr int64_t kElementsPerBlock = kBlockSize * (16 / sizeof(T));

template <typename T>
constexpr bool per_tensor_quant_fp8_grid_fits(int64_t num_elements) {
  constexpr int64_t kMaxGridX = std::numeric_limits<int32_t>::max();
  return num_elements <= kMaxGridX * kElementsPerBlock<T>;
}

// Check the last legal element and the first one requiring a grid larger than INT32_MAX.
static_assert(per_tensor_quant_fp8_grid_fits<fp16_t>(4'398'046'509'056));
static_assert(!per_tensor_quant_fp8_grid_fits<fp16_t>(4'398'046'509'057));
static_assert(per_tensor_quant_fp8_grid_fits<bf16_t>(4'398'046'509'056));
static_assert(!per_tensor_quant_fp8_grid_fits<bf16_t>(4'398'046'509'057));
static_assert(per_tensor_quant_fp8_grid_fits<float>(2'199'023'254'528));
static_assert(!per_tensor_quant_fp8_grid_fits<float>(2'199'023'254'529));

template <bool kIsStatic, bool kSkipQuant, typename DType>
void per_tensor_quant_fp8_impl(
    tvm::ffi::TensorView input, tvm::ffi::TensorView output_q, tvm::ffi::TensorView output_s) {
  using namespace host;
  static_assert(
      !(kIsStatic && kSkipQuant),
      "kIsStatic+kSkipQuant=no work. Use per_tensor_absmax_fp8 for absmax-only "
      "or per_tensor_quant_fp8<is_static=true> for static-scale quant.");

  static_assert(16 % sizeof(DType) == 0 && sizeof(fp8_e4m3_t) == 1);
  constexpr uint32_t kVecSize = 16 / sizeof(DType);

  auto device = SymbolicDevice{};
  auto N = SymbolicSize{"num_elements"};
  device.set_options<kDLGPU>();

  TensorMatcher({N})  //
      .with_dtype<DType>()
      .with_device(device)
      .verify(input);
  if constexpr (!kSkipQuant) {
    TensorMatcher({N})  //
        .with_dtype<fp8_e4m3_t>()
        .with_device(device)
        .verify(output_q);
  }
  TensorMatcher({1})  //
      .with_dtype<float>()
      .with_device(device)
      .verify(output_s);

  const auto num_elements = N.unwrap();
  if (num_elements == 0) {
    return;
  }

  if (num_elements >= static_cast<int64_t>(kVecSize)) {
    CHECK_HOST(std::bit_cast<uintptr_t>(input.data_ptr()) % 16 == 0)
        << "per_tensor_quant_fp8: input data pointer must be 16-byte aligned when num_elements >= " << kVecSize;
    if constexpr (!kSkipQuant) {
      CHECK_HOST(std::bit_cast<uintptr_t>(output_q.data_ptr()) % kVecSize == 0)
          << "per_tensor_quant_fp8: output_q data pointer must be " << kVecSize
          << "-byte aligned when num_elements >= " << kVecSize;
    }
  }

  CHECK_HOST(per_tensor_quant_fp8_grid_fits<DType>(num_elements))
      << "per_tensor_quant_fp8: num_elements exceeds max grid.x launch capacity: " << num_elements;
  const int64_t num_blocks = div_ceil(num_elements, kElementsPerBlock<DType>);

  if constexpr (!kIsStatic) {
    LaunchKernel(static_cast<uint32_t>(num_blocks), kBlockSize, device.unwrap())(
        per_tensor_absmax_kernel<DType>,
        static_cast<const DType*>(input.data_ptr()),
        static_cast<float*>(output_s.data_ptr()),
        static_cast<int64_t>(num_elements));
  }

  if constexpr (!kSkipQuant) {
    LaunchKernel(static_cast<uint32_t>(num_blocks), kBlockSize, device.unwrap())(
        per_tensor_quant_fp8_kernel<DType, fp8_e4m3_t>,
        static_cast<const DType*>(input.data_ptr()),
        static_cast<fp8_e4m3_t*>(output_q.data_ptr()),
        static_cast<const float*>(output_s.data_ptr()),
        static_cast<int64_t>(num_elements));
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
