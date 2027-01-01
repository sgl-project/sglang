// SPDX-License-Identifier: Apache-2.0
#include <sgl_kernel/tensor.h>  // For TensorMatcher and symbolic dimensions

#include <sgl_kernel/utils.cuh>  // For LaunchKernel and BF16 types
#include <sgl_kernel/vec.cuh>    // For AlignedVector

#include <tvm/ffi/optional.h>

#include <cstdint>

namespace sglang {
namespace {
constexpr int kHeadWidth = 128;
constexpr int kRotaryHalf = 48;
constexpr int kQHeads = 32;
constexpr int kKVHeads = 8;
constexpr int kNormHeads = kQHeads + kKVHeads;
constexpr int kQKVHeads = kQHeads + 2 * kKVHeads;
constexpr int kWarpsPerBlock = 8;
constexpr int kLanes = 32;
constexpr int kValuesPerLane = 4;

using BFloat4 = device::AlignedVector<bf16_t, kValuesPerLane>;

template <typename Weight>
__global__ void qk_norm_rope_kernel(
    const BFloat4* __restrict__ qkv,
    const float* __restrict__ rope,
    const Weight* __restrict__ q_gamma,
    const Weight* __restrict__ k_gamma,
    const int64_t* __restrict__ modalities,
    BFloat4* __restrict__ q_out,
    BFloat4* __restrict__ k_out,
    int64_t tokens,
    int num_modalities,
    float q_eps,
    float k_eps) {
  const int64_t head_index = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + threadIdx.y;
  const int64_t token = head_index / kNormHeads;
  if (token >= tokens) {
    return;
  }
  const int head = head_index % kNormHeads;
  const int lane = threadIdx.x;
  const int channel = lane * kValuesPerLane;
  const auto packed = qkv[(token * kQKVHeads + head) * kLanes + lane];
  float values[kValuesPerLane];
#pragma unroll
  for (int i = 0; i < kValuesPerLane; ++i) {
    values[i] = __bfloat162float(packed[i]);
  }

  // ATen mean for the contiguous FP32 squares uses four adjacent values per lane.
  float sum = values[0] * values[0] + values[1] * values[1];
  sum += values[2] * values[2];
  sum += values[3] * values[3];
  constexpr unsigned kMask = 0xffffffff;
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(kMask, sum, offset);
  }
  const bool is_q = head < kQHeads;
  const float inv_rms = rsqrtf(__shfl_sync(kMask, sum, 0) * (1.0f / kHeadWidth) + (is_q ? q_eps : k_eps));
  const int64_t modality = modalities ? modalities[token] : 0;
  if (uint64_t(modality) >= uint64_t(num_modalities)) {
    __trap();
  }
  const auto* gamma = (is_q ? q_gamma : k_gamma) + modality * kHeadWidth + channel;

  // A paired rotary channel is 12 lanes away. Every lane reaches the shuffle.
  const int half_lanes = kRotaryHalf / kValuesPerLane;
  const bool first_half = lane < half_lanes;
  const int pair_lane = first_half ? lane + half_lanes : lane - half_lanes;
  const int rope_channel = (first_half ? lane : pair_lane) * kValuesPerLane;
  const float* rope_row = rope + token * (2 * kRotaryHalf);
  BFloat4 output;
#pragma unroll
  for (int i = 0; i < kValuesPerLane; ++i) {
    const float rounded = __bfloat162float(__float2bfloat16_rn(values[i] * inv_rms * static_cast<float>(gamma[i])));
    const float paired = __shfl_sync(kMask, rounded, pair_lane);
    float rotated = rounded;
    if (channel < 2 * kRotaryHalf) {
      const float sin = rope_row[rope_channel + i];
      const float cos = rope_row[kRotaryHalf + rope_channel + i];
      rotated = rounded * cos + (first_half ? -paired : paired) * sin;
    }
    output[i] = __float2bfloat16_rn(rotated);
  }
  if (is_q) {
    q_out[(token * kQHeads + head) * kLanes + lane] = output;
  } else {
    k_out[(token * kKVHeads + head - kQHeads) * kLanes + lane] = output;
  }
}

template <typename Weight>
void magi2_qk_norm_rope(
    tvm::ffi::TensorView q_out,
    tvm::ffi::TensorView k_out,
    tvm::ffi::TensorView qkv,
    tvm::ffi::TensorView rope,
    tvm::ffi::TensorView q_gamma,
    tvm::ffi::TensorView k_gamma,
    tvm::ffi::Optional<tvm::ffi::TensorView> modalities,
    float q_eps,
    float k_eps) {
  using namespace host;
  auto tokens = SymbolicSize{"tokens"};
  auto weight_size = SymbolicSize{"weight_size"};
  auto device = SymbolicDevice{};
  TensorMatcher({tokens, kQKVHeads * kHeadWidth}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(qkv);
  TensorMatcher({tokens, kQHeads, kHeadWidth}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(q_out);
  TensorMatcher({tokens, kKVHeads, kHeadWidth}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).verify(k_out);
  TensorMatcher({tokens, 2 * kRotaryHalf}).with_dtype<float>().with_device<kDLCUDA>(device).verify(rope);
  TensorMatcher({weight_size})
      .with_dtype<Weight>()
      .template with_device<kDLCUDA>(device)
      .verify(q_gamma)
      .verify(k_gamma);
  const auto size = weight_size.unwrap();
  RuntimeCheck(tokens.unwrap() >= 16, "Expected at least 16 tokens");
  RuntimeCheck(
      size == kHeadWidth || (modalities.has_value() && size == 3 * kHeadWidth),
      "Expected one or three modality weights");
  RuntimeCheck(
      reinterpret_cast<uintptr_t>(qkv.data_ptr()) % alignof(BFloat4) == 0 &&
          reinterpret_cast<uintptr_t>(q_out.data_ptr()) % alignof(BFloat4) == 0 &&
          reinterpret_cast<uintptr_t>(k_out.data_ptr()) % alignof(BFloat4) == 0,
      "Expected eight-byte alignment");

  const int64_t* tags = nullptr;
  if (modalities.has_value()) {
    TensorMatcher({tokens}).with_dtype<int64_t>().with_device<kDLCUDA>(device).verify(modalities.value());
    tags = static_cast<const int64_t*>(modalities.value().data_ptr());
  }
  LaunchKernel(
      div_ceil(tokens.unwrap() * kNormHeads, int64_t(kWarpsPerBlock)), dim3(kLanes, kWarpsPerBlock), device.unwrap())(
      qk_norm_rope_kernel<Weight>,
      static_cast<const BFloat4*>(qkv.data_ptr()),
      static_cast<const float*>(rope.data_ptr()),
      static_cast<const Weight*>(q_gamma.data_ptr()),
      static_cast<const Weight*>(k_gamma.data_ptr()),
      tags,
      static_cast<BFloat4*>(q_out.data_ptr()),
      static_cast<BFloat4*>(k_out.data_ptr()),
      tokens.unwrap(),
      int(size / kHeadWidth),
      q_eps,
      k_eps);
}

}  // namespace

}  // namespace sglang
