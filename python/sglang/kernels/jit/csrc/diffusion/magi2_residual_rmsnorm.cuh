// SPDX-License-Identifier: Apache-2.0
#include <sgl_kernel/tensor.h>  // For TensorMatcher and symbolic dimensions

#include <sgl_kernel/utils.cuh>  // For LaunchKernel and BF16 types
#include <sgl_kernel/vec.cuh>    // For AlignedVector

#include <tvm/ffi/optional.h>

#include <cstdint>

namespace sglang {
namespace {
constexpr int kWidth = 4096;
constexpr int kLanes = 32;
constexpr int kRowsPerBlock = 4;
constexpr int kVectorSize = 4;

using BFloat4 = device::AlignedVector<bf16_t, kVectorSize>;

template <typename Weight>
__global__ void residual_norm_kernel(
    const BFloat4* __restrict__ input,
    const BFloat4* __restrict__ delta,
    const Weight* __restrict__ gamma,
    const int64_t* __restrict__ modalities,
    BFloat4* __restrict__ residual,
    BFloat4* __restrict__ normalized,
    int64_t rows,
    int num_modalities,
    float eps) {
  constexpr int kVectorsPerRow = kWidth / kVectorSize;
  __shared__ BFloat4 row_cache[kRowsPerBlock][kVectorsPerRow];
  const int lane = threadIdx.x;
  const int warp = threadIdx.y;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock + warp;
  if (row >= rows) {
    return;
  }
  const int64_t base = row * kVectorsPerRow;
  float accum[kVectorSize] = {};
  for (int j = lane; j < kVectorsPerRow; j += kLanes) {
    const BFloat4 a = input[base + j];
    const BFloat4 b = delta[base + j];
    BFloat4 result;
#pragma unroll
    for (int k = 0; k < kVectorSize; ++k) {
      // Round the residual before using it in the FP32 reduction.
      result[k] = __float2bfloat16_rn(__bfloat162float(a[k]) + __bfloat162float(b[k]));
      const float rounded = __bfloat162float(result[k]);
      accum[k] += rounded * rounded;
    }
    residual[base + j] = result;
    row_cache[warp][j] = result;
  }
  // Match ATen FP32 mean: fold each lane's four accumulators, then the warp.
  float sum = accum[0] + accum[1];
  sum += accum[2];
  sum += accum[3];
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(0xffffffff, sum, offset);
  }
  const float inv_rms = rsqrtf(__shfl_sync(0xffffffff, sum, 0) * (1.0f / kWidth) + eps);
  const int64_t modality = modalities ? modalities[row] : 0;
  if (uint64_t(modality) >= uint64_t(num_modalities)) {
    __trap();
  }
  const Weight* gamma_row = gamma + modality * kWidth;

  for (int j = lane; j < kVectorsPerRow; j += kLanes) {
    const BFloat4 value = row_cache[warp][j];
    BFloat4 out;
#pragma unroll
    for (int k = 0; k < kVectorSize; ++k) {
      const float scaled = __bfloat162float(value[k]) * inv_rms;
      out[k] = __float2bfloat16_rn(scaled * static_cast<float>(gamma_row[j * kVectorSize + k]));
    }
    normalized[base + j] = out;
  }
}

template <typename Weight>
void magi2_residual_rmsnorm(
    tvm::ffi::TensorView residual,
    tvm::ffi::TensorView normalized,
    tvm::ffi::TensorView input,
    tvm::ffi::TensorView delta,
    tvm::ffi::TensorView gamma,
    tvm::ffi::Optional<tvm::ffi::TensorView> modalities,
    float eps) {
  using namespace host;
  auto rows = SymbolicSize{"rows"};
  auto weight_size = SymbolicSize{"weight_size"};
  auto device = SymbolicDevice{};
  TensorMatcher({rows, kWidth})
      .with_dtype<bf16_t>()
      .with_device<kDLCUDA>(device)
      .verify(input)
      .verify(delta)
      .verify(residual)
      .verify(normalized);
  TensorMatcher({weight_size}).with_dtype<Weight>().template with_device<kDLCUDA>(device).verify(gamma);
  const auto size = weight_size.unwrap();
  RuntimeCheck(rows.unwrap() >= 16, "Expected at least 16 rows");
  RuntimeCheck(
      size == kWidth || (modalities.has_value() && size == 3 * kWidth), "Expected one or three modality weights");
  RuntimeCheck(
      reinterpret_cast<uintptr_t>(input.data_ptr()) % alignof(BFloat4) == 0 &&
          reinterpret_cast<uintptr_t>(delta.data_ptr()) % alignof(BFloat4) == 0 &&
          reinterpret_cast<uintptr_t>(residual.data_ptr()) % alignof(BFloat4) == 0 &&
          reinterpret_cast<uintptr_t>(normalized.data_ptr()) % alignof(BFloat4) == 0,
      "Expected eight-byte alignment");

  const int64_t* tags = nullptr;
  if (modalities.has_value()) {
    TensorMatcher({rows}).with_dtype<int64_t>().with_device<kDLCUDA>(device).verify(modalities.value());
    tags = static_cast<const int64_t*>(modalities.value().data_ptr());
  }
  LaunchKernel(div_ceil(rows.unwrap(), int64_t(kRowsPerBlock)), dim3(kLanes, kRowsPerBlock), device.unwrap())(
      residual_norm_kernel<Weight>,
      static_cast<const BFloat4*>(input.data_ptr()),
      static_cast<const BFloat4*>(delta.data_ptr()),
      static_cast<const Weight*>(gamma.data_ptr()),
      tags,
      static_cast<BFloat4*>(residual.data_ptr()),
      static_cast<BFloat4*>(normalized.data_ptr()),
      rows.unwrap(),
      int(size / kWidth),
      eps);
}

}  // namespace

}  // namespace sglang
