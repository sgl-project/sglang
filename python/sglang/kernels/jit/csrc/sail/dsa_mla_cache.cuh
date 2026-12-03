#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace sglang::sail_dsa_mla {

constexpr uint32_t kWarps = 4;
constexpr uint32_t kThreads = 128;
constexpr uint32_t kSplit = UINT32_MAX;

template <typename KeyT, int64_t kNopeDim, int64_t kGroupSize>
SGL_DEVICE void quantize_group(const void* nope, void* output, uint32_t group, uint32_t lane) {
  using namespace device;
  static_assert(std::is_same_v<KeyT, bf16_t>);
  constexpr uint32_t kPairs = std::min(int64_t{2}, div_ceil(kGroupSize, int64_t{64}));
  constexpr uint32_t kLanes = std::min(int64_t{32}, kGroupSize / (2 * kPairs));
  constexpr uint32_t kVectors = kGroupSize / (2 * kPairs);
  constexpr uint32_t kPasses = kVectors / kLanes;
  static_assert(kLanes > 0 && kVectors % kLanes == 0);
  using Input = AlignedVector<packed_t<KeyT>, kPairs>;
  using Output = AlignedVector<fp8x2_e4m3_t, kPairs>;
  const bool active = kLanes == 32 || lane < kLanes;
  fp32x2_t values[kPasses][kPairs];
  float absmax = 0.0f;
  if (active) {
#pragma unroll
    for (uint32_t pass = 0; pass < kPasses; ++pass) {
      Input input;
      input.load(nope, group * kVectors + pass * kLanes + lane);
#pragma unroll
      for (uint32_t pair = 0; pair < kPairs; ++pair) {
        values[pass][pair] = cast<fp32x2_t>(input[pair]);
        absmax = fmaxf(absmax, fabsf(values[pass][pair].x));
        absmax = fmaxf(absmax, fabsf(values[pass][pair].y));
      }
    }
  }
  absmax = warp::reduce_max<kLanes>(absmax);
  const float scale = absmax * (1.0f / kFP8E4M3Max);
  const float inv = __fdividef(1.0f, scale);
  if (active) {
#pragma unroll
    for (uint32_t pass = 0; pass < kPasses; ++pass) {
      Output out;
#pragma unroll
      for (uint32_t pair = 0; pair < kPairs; ++pair) {
        const float x = math::max(math::min(values[pass][pair].x * inv, kFP8E4M3Max), -kFP8E4M3Max);
        const float y = math::max(math::min(values[pass][pair].y * inv, kFP8E4M3Max), -kFP8E4M3Max);
        out[pair] = fp8x2_e4m3_t{fp32x2_t{x, y}};
      }
      out.store(output, group * kVectors + pass * kLanes + lane);
    }
  }
  if (lane == 0) static_cast<float*>(pointer::offset(output, kNopeDim))[group] = scale;
}

template <typename KeyT, int64_t kNopeDim, int64_t kRopeDim, int64_t kGroupSize>
__global__ void quantize_cache(
    const void* nope,
    const void* rope,
    void* output,
    void* rope_output,
    int64_t nope_stride,
    int64_t rope_stride,
    int64_t output_stride,
    int64_t rope_output_stride,
    uint64_t quota,
    uint32_t remainder) {
  using namespace device;
  constexpr uint32_t kGroups = kNopeDim / kGroupSize;
  constexpr uint32_t kRopePairs = kRopeDim / 2;
  constexpr uint32_t kPairsPerGroup = kRopePairs / kGroups;
  constexpr uint32_t kExtraPairs = kRopePairs % kGroups;
  constexpr uint32_t kPairBytes = sizeof(packed_t<KeyT>);
  const uint32_t lane = get_lane_id();
  if (remainder == kSplit) {
    const int64_t row = blockIdx.x;
    const uint32_t group = blockIdx.y;
    if (group < kGroups) {
      quantize_group<KeyT, kNopeDim, kGroupSize>(
          pointer::offset(nope, row * nope_stride), pointer::offset(output, row * output_stride), group, lane);
    } else {
#pragma unroll
      for (uint32_t base = 0; base < kRopePairs; base += 32) {
        const uint32_t pair = base + lane;
        if (kRopePairs % 32 == 0 || pair < kRopePairs) {
          AlignedVector<packed_t<KeyT>, 1> value;
          value.load(pointer::offset(rope, row * rope_stride + pair * kPairBytes));
          value.store(pointer::offset(rope_output, row * rope_output_stride + pair * kPairBytes));
        }
      }
    }
    return;
  }
  const uint32_t warp = threadIdx.x / 32;
  const uint64_t begin = static_cast<uint64_t>(blockIdx.x) * quota + min(blockIdx.x, remainder);
  const uint64_t end = begin + quota + (blockIdx.x < remainder);
  for (uint64_t base = begin; base < end; base += kWarps) {
    const uint64_t work = base + warp;
    if (work < end) {
      const uint64_t row = work / kGroups;
      const uint32_t group = static_cast<uint32_t>(work % kGroups);
      quantize_group<KeyT, kNopeDim, kGroupSize>(
          pointer::offset(nope, row * nope_stride), pointer::offset(output, row * output_stride), group, lane);
      const uint32_t count = kPairsPerGroup + (group < kExtraPairs);
      if (lane < count) {
        const uint32_t offset = (group * kPairsPerGroup + min(group, kExtraPairs) + lane) * kPairBytes;
        AlignedVector<packed_t<KeyT>, 1> value;
        value.load(pointer::offset(rope, row * rope_stride + offset));
        value.store(pointer::offset(rope_output, row * rope_output_stride + offset));
      }
    }
  }
}

}  // namespace sglang::sail_dsa_mla

namespace sglang {

template <typename KeyT, int64_t kNopeDim, int64_t kRopeDim, int64_t kGroupSize>
struct SailQuantizeMLACacheKernel {
  static_assert(kNopeDim > 0 && kGroupSize >= 16 && kNopeDim % kGroupSize == 0);
  static_assert((kGroupSize & (kGroupSize - 1)) == 0);
  static_assert(kRopeDim == 0 || kRopeDim == 64);
  static_assert(kNopeDim / kGroupSize < 65535);
  static constexpr uint32_t kGroups = kNopeDim / kGroupSize;
  static constexpr uint32_t kInputAlignment = sizeof(packed_t<KeyT>) * std::min(int64_t{2}, (kGroupSize + 63) / 64);
  static constexpr auto kernel = sail_dsa_mla::quantize_cache<KeyT, kNopeDim, kRopeDim, kGroupSize>;

  static void
  run(tvm::ffi::TensorView output,
      tvm::ffi::TensorView rope_output,
      tvm::ffi::TensorView nope,
      tvm::ffi::TensorView rope) {
    using namespace host;
    auto N = SymbolicSize{"rows"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({N, kNopeDim})  //
        .with_strides({-1, 1})
        .with_dtype<KeyT>()
        .with_device(device)
        .ensure_alignment(kInputAlignment)
        .verify(nope);
    TensorMatcher({N, kRopeDim})  //
        .with_strides({-1, 1})
        .with_dtype<KeyT>()
        .with_device(device)
        .ensure_alignment(4)
        .verify(rope);
    TensorMatcher({N, kNopeDim + kGroups * 4})  //
        .with_dtype<uint8_t>()
        .with_device(device)
        .ensure_alignment(4)
        .verify(output);
    TensorMatcher({N, kRopeDim * 2})  //
        .with_dtype<uint8_t>()
        .with_device(device)
        .ensure_alignment(4)
        .verify(rope_output);
    CHECK_HOST(N.unwrap() >= 0);
    const uint64_t groups = static_cast<uint64_t>(N.unwrap()) * kGroups;
    if (groups == 0) return;
    const auto sms = static_cast<uint64_t>(runtime::get_sm_count(device.unwrap().device_id));
    const auto large_occupancy = runtime::get_blocks_per_sm(kernel, sail_dsa_mla::kThreads);
    const auto small_occupancy = runtime::get_blocks_per_sm(kernel, 32);
    CHECK_HOST(large_occupancy > 0 && small_occupancy > 0);
    constexpr uint64_t kLimit = std::numeric_limits<int32_t>::max();
    const uint64_t budget = std::min(sms * large_occupancy, kLimit);
    const uint64_t small_budget = std::min(sms * small_occupancy, kLimit);
    const auto blocks = static_cast<uint32_t>(std::min((groups - 1) / 4 + 1, budget));
    const auto launch = [&](auto grid, uint32_t threads, uint32_t remainder) {
      LaunchKernel(grid, threads, device.unwrap())(
          kernel,
          nope.data_ptr(),
          rope.data_ptr(),
          output.data_ptr(),
          rope_output.data_ptr(),
          nope.stride(0) * static_cast<int64_t>(sizeof(KeyT)),
          rope.stride(0) * static_cast<int64_t>(sizeof(KeyT)),
          output.stride(0),
          rope_output.stride(0),
          groups / blocks,
          remainder);
    };
    if (static_cast<uint64_t>(N.unwrap()) <= small_budget / (kGroups + 1)) {
      launch(dim3(static_cast<uint32_t>(N.unwrap()), kGroups + 1), 32, sail_dsa_mla::kSplit);
    } else {
      launch(dim3(blocks), sail_dsa_mla::kThreads, static_cast<uint32_t>(groups % blocks));
    }
  }
};

}  // namespace sglang
