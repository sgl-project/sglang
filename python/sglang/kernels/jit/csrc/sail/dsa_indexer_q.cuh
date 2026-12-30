#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace sglang {
namespace sail_dsa {

constexpr uint32_t kBlockSize = 256;
constexpr uint32_t kWarps = kBlockSize / device::kWarpThreads;

struct QParams {
  const void* q;
  void* output;
  int32_t* scales;
  const void* gate;
  void* weights;
  const float* rope;
  const void* positions;
  float gate_scale;
  uint32_t rows;
  uint32_t heads;
};

SGL_DEVICE uint8_t e2m1(float x) {
  const float mag = fminf(fabsf(x), 6.0f);
  const float step = mag < 2.0f ? 0.5f : (mag < 4.0f ? 1.0f : 2.0f);
  const float q = rintf(mag / step) * step;
  const uint32_t idx = q < 2.0f ? static_cast<uint32_t>(q * 2.0f)
                                : (q < 4.0f ? static_cast<uint32_t>(q) + 2u : static_cast<uint32_t>(q * 0.5f) + 4u);
  return static_cast<uint8_t>(idx | (__float_as_uint(x) >> 31 << 3));
}

template <typename DType, typename PosT, bool kFP4>
__global__ __launch_bounds__(kBlockSize) void q_rope_quant(QParams p) {
  using namespace device;
  static_assert(kWarpThreads == 32);
  constexpr uint32_t kDim = 128;
  const uint32_t lane = get_lane_id();
  const uint32_t work = blockIdx.x * kWarps + threadIdx.x / kWarpThreads;
  if (work >= p.rows * p.heads) return;
  const uint32_t row = work / p.heads;
  const auto position = static_cast<const PosT*>(p.positions)[row];
  const float* rope = p.rope + static_cast<int64_t>(position) * 64;
  AlignedVector<DType, 4> input;
  input.load(static_cast<const DType*>(p.q) + static_cast<uint64_t>(work) * kDim, lane);
  AlignedVector<float, 4> data;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    data[i] = cast<float>(input[i]);
  if (lane < 16) {
    const uint32_t pair = lane * 2;
    const float xr = data[0], xi = data[1], yr = data[2], yi = data[3];
    data[0] = xr * rope[pair] - xi * rope[32 + pair];
    data[1] = xr * rope[32 + pair] + xi * rope[pair];
    data[2] = yr * rope[pair + 1] - yi * rope[33 + pair];
    data[3] = yr * rope[33 + pair] + yi * rope[pair + 1];
    if constexpr (kFP4) {
#pragma unroll
      for (int i = 0; i < 4; ++i)
        data[i] = cast<float>(cast<DType>(data[i]));
    }
  }
  float local_max = math::abs(data[0]);
#pragma unroll
  for (int i = 1; i < 4; ++i)
    local_max = math::max(local_max, math::abs(data[i]));
  const float weight = cast<float>(static_cast<const DType*>(p.gate)[work]);
  if constexpr (kFP4) {
    const float amax = fmaxf(warp::reduce_max<8>(local_max), 1e-4f);
    const uint32_t exponent = (__float_as_uint(amax / 6.0f) + 0x007FFFFFu) & 0x7F800000u;
    const uint32_t biased = min(exponent >> 23, 254u);
    const float inv = __uint_as_float((254u - biased) << 23);
    const uint8_t lo = e2m1(data[0] * inv) | static_cast<uint8_t>(e2m1(data[1] * inv) << 4);
    const uint8_t hi = e2m1(data[2] * inv) | static_cast<uint8_t>(e2m1(data[3] * inv) << 4);
    auto* output = static_cast<uint16_t*>(p.output) + static_cast<uint64_t>(work) * 32;
    output[lane] = static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8);
    if (lane % 8 == 0) reinterpret_cast<uint8_t*>(p.scales + work)[lane / 8] = static_cast<uint8_t>(biased);
    if (lane == 0) static_cast<bf16_t*>(p.weights)[work] = cast<bf16_t>(weight * p.gate_scale);
  } else {
    const float scale = fmaxf(warp::reduce_max(local_max), 1e-4f) / 127.0f;
    const float inv_scale = 1.0f / scale;
    AlignedVector<int8_t, 4> output;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      output[i] = static_cast<int8_t>(fminf(127.0f, fmaxf(-127.0f, rintf(data[i] * inv_scale))));
    output.store(static_cast<int8_t*>(p.output) + static_cast<uint64_t>(work) * kDim, lane);
    if (lane == 0) static_cast<float*>(p.weights)[work] = weight * p.gate_scale * scale;
  }
}

template <typename DType, bool kFP4>
void launch(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView output,
    tvm::ffi::TensorView gate,
    tvm::ffi::TensorView weights,
    double gate_scale,
    tvm::ffi::TensorView rope,
    tvm::ffi::TensorView positions,
    int32_t* scales = nullptr) {
  using namespace host;
  auto B = SymbolicSize{"rows"};
  auto H = SymbolicSize{"heads"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({B, H, 128}).with_dtype<DType>().with_device(device).ensure_alignment(4 * sizeof(DType)).verify(q);
  TensorMatcher({B, H, kFP4 ? 64 : 128}).with_dtype<int8_t>().with_device(device).ensure_alignment(4).verify(output);
  TensorMatcher({B, H}).with_dtype<DType>().with_device(device).verify(gate);
  using WeightT = std::conditional_t<kFP4, bf16_t, float>;
  TensorMatcher({B, H, 1}).with_dtype<WeightT>().with_device(device).verify(weights);
  TensorMatcher({-1, 64}).with_dtype<float>().with_device(device).verify(rope);
  auto pos_dtype = SymbolicDType{};
  TensorMatcher({B}).with_dtype<int32_t, int64_t>(pos_dtype).with_device(device).verify(positions);
  CHECK_HOST(B.unwrap() >= 0 && H.unwrap() > 0 && B.unwrap() <= UINT32_MAX / H.unwrap());
  if (B.unwrap() == 0) return;
  const auto params = QParams{
      q.data_ptr(),
      output.data_ptr(),
      scales,
      gate.data_ptr(),
      weights.data_ptr(),
      static_cast<const float*>(rope.data_ptr()),
      positions.data_ptr(),
      static_cast<float>(gate_scale),
      static_cast<uint32_t>(B.unwrap()),
      static_cast<uint32_t>(H.unwrap())};
  const auto kernel =
      pos_dtype.is_type<int32_t>() ? q_rope_quant<DType, int32_t, kFP4> : q_rope_quant<DType, int64_t, kFP4>;
  LaunchKernel(div_ceil(params.rows * params.heads, kWarps), kBlockSize, device.unwrap())(kernel, params);
}

}  // namespace sail_dsa

template <typename DType, bool kUsePDL>
struct FusedQIndexerRopeFirstInt8Kernel {
  static_assert(!kUsePDL);
  static void forward(
      tvm::ffi::TensorView q,
      tvm::ffi::TensorView output,
      tvm::ffi::TensorView gate,
      tvm::ffi::TensorView weights,
      double gate_scale,
      tvm::ffi::TensorView rope,
      tvm::ffi::TensorView positions) {
    sail_dsa::launch<DType, false>(q, output, gate, weights, gate_scale, rope, positions);
  }
};

template <typename DType, bool kUsePDL>
struct FusedQIndexerRopeFirstFp4QuantKernel {
  static_assert(!kUsePDL);
  static void forward(
      tvm::ffi::TensorView q,
      tvm::ffi::TensorView output,
      tvm::ffi::TensorView scales,
      tvm::ffi::TensorView gate,
      tvm::ffi::TensorView weights,
      double gate_scale,
      tvm::ffi::TensorView rope,
      tvm::ffi::TensorView positions) {
    host::TensorMatcher({q.size(0), q.size(1)}).with_dtype<int32_t>().with_device(q.device()).verify(scales);
    sail_dsa::launch<DType, true>(
        q, output, gate, weights, gate_scale, rope, positions, static_cast<int32_t*>(scales.data_ptr()));
  }
};

}  // namespace sglang
