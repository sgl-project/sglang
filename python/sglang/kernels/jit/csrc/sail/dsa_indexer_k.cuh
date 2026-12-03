#pragma once

#include "dsa_indexer_q.cuh"

namespace sglang::sail_dsa {

struct KParams {
  const void* input;
  uint8_t* cache;
  const int64_t* slots;
  const float* weight;
  const float* bias;
  const float* rope;
  const void* positions;
  int64_t input_stride;
  int64_t cache_stride;
  uint32_t rows;
  float eps;
};

template <typename DType, typename PosT, uint32_t kPageSize, uint32_t kDcpSize, uint32_t kDcpRank>
__global__ __launch_bounds__(128) void k_norm_rope_store(KParams p) {
  using namespace device;
  static_assert(kWarpThreads == 32);
  static_assert(kDcpRank < kDcpSize);
  constexpr uint32_t kDim = 128;
  const uint32_t lane = get_lane_id();
  const uint32_t row = blockIdx.x * 4 + threadIdx.x / kWarpThreads;
  if (row >= p.rows) return;
  int64_t slot = p.slots[row];
  if (slot < 0 || slot % kDcpSize != kDcpRank) return;
  slot /= kDcpSize;
  const auto position = static_cast<const PosT*>(p.positions)[row];
  const float* rope = p.rope + static_cast<int64_t>(position) * 64;
  AlignedVector<DType, 4> input;
  AlignedVector<float, 4> data, gamma, beta;
  input.load(static_cast<const DType*>(p.input) + row * p.input_stride, lane);
  gamma.load(p.weight, lane);
  beta.load(p.bias, lane);
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    data[i] = cast<float>(input[i]);
    sum += data[i];
  }
  const float mean = warp::reduce_sum(sum) / kDim;
  float var = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float centered = data[i] - mean;
    var += centered * centered;
  }
  const float inv_std = math::rsqrt(warp::reduce_sum(var) / kDim + p.eps);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    data[i] = (data[i] - mean) * inv_std * gamma[i] + beta[i];
  if (lane < 16) {
    const uint32_t pair = lane * 2;
    const float xr = data[0], xi = data[1], yr = data[2], yi = data[3];
    data[0] = xr * rope[pair] - xi * rope[32 + pair];
    data[1] = xr * rope[32 + pair] + xi * rope[pair];
    data[2] = yr * rope[pair + 1] - yi * rope[33 + pair];
    data[3] = yr * rope[33 + pair] + yi * rope[pair + 1];
  }
#pragma unroll
  for (int i = 0; i < 4; ++i)
    data[i] = cast<float>(cast<DType>(data[i]));
  float local_max = math::abs(data[0]);
#pragma unroll
  for (int i = 1; i < 4; ++i)
    local_max = math::max(local_max, math::abs(data[i]));
  const float amax = fmaxf(warp::reduce_max<8>(local_max), 1e-4f);
  const uint32_t exponent = (__float_as_uint(amax / 6.0f) + 0x007FFFFFu) & 0x7F800000u;
  const uint32_t biased = min(exponent >> 23, 254u);
  const float inv = __uint_as_float((254u - biased) << 23);
  const uint8_t lo = e2m1(data[0] * inv) | static_cast<uint8_t>(e2m1(data[1] * inv) << 4);
  const uint8_t hi = e2m1(data[2] * inv) | static_cast<uint8_t>(e2m1(data[3] * inv) << 4);
  auto* page = p.cache + (slot / kPageSize) * p.cache_stride;
  auto* values = reinterpret_cast<uint16_t*>(page + (slot % kPageSize) * 64);
  values[lane] = static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8);
  if (lane % 8 == 0) page[kPageSize * 64 + (slot % kPageSize) * 4 + lane / 8] = static_cast<uint8_t>(biased);
}

}  // namespace sglang::sail_dsa

namespace sglang {

template <typename DType, uint32_t kPageSize, uint32_t kDcpSize, uint32_t kDcpRank>
struct SailFusedKIndexerMXFP4Kernel {
  static_assert(kPageSize > 0 && kDcpSize > 0 && kDcpRank < kDcpSize);
  static void forward(
      tvm::ffi::TensorView input,
      tvm::ffi::TensorView cache,
      tvm::ffi::TensorView slots,
      tvm::ffi::TensorView weight,
      tvm::ffi::TensorView bias,
      tvm::ffi::TensorView rope,
      tvm::ffi::TensorView positions,
      double eps) {
    using namespace host;
    auto B = SymbolicSize{"rows"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({B, 128})  //
        .with_strides({-1, 1})
        .with_dtype<DType>()
        .with_device(device)
        .ensure_alignment(4 * sizeof(DType))
        .verify(input);
    TensorMatcher({-1, kPageSize * 68})  //
        .with_strides({-1, 1})
        .with_dtype<uint8_t>()
        .with_device(device)
        .ensure_alignment(2)
        .verify(cache);
    TensorMatcher({B}).with_dtype<int64_t>().with_device(device).verify(slots);
    TensorMatcher({128}).with_dtype<float>().with_device(device).ensure_alignment(16).verify(weight).verify(bias);
    TensorMatcher({-1, 64}).with_dtype<float>().with_device(device).verify(rope);
    auto pos_dtype = SymbolicDType{};
    TensorMatcher({B}).with_dtype<int32_t, int64_t>(pos_dtype).with_device(device).verify(positions);
    CHECK_HOST(B.unwrap() >= 0 && B.unwrap() <= UINT32_MAX);
    if (B.unwrap() == 0) return;
    const auto p = sail_dsa::KParams{
        input.data_ptr(),
        static_cast<uint8_t*>(cache.data_ptr()),
        static_cast<const int64_t*>(slots.data_ptr()),
        static_cast<const float*>(weight.data_ptr()),
        static_cast<const float*>(bias.data_ptr()),
        static_cast<const float*>(rope.data_ptr()),
        positions.data_ptr(),
        input.stride(0),
        cache.stride(0),
        static_cast<uint32_t>(B.unwrap()),
        static_cast<float>(eps)};
    const auto kernel = pos_dtype.is_type<int32_t>()
                            ? sail_dsa::k_norm_rope_store<DType, int32_t, kPageSize, kDcpSize, kDcpRank>
                            : sail_dsa::k_norm_rope_store<DType, int64_t, kPageSize, kDcpSize, kDcpRank>;
    LaunchKernel(div_ceil(p.rows, 4u), 128, device.unwrap())(kernel, p);
  }
};

}  // namespace sglang
