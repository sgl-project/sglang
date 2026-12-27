// Gated residual update followed by a modulated RMS norm, one row per CTA:
//   hidden[M, H] += branch[M, H] * gate[H]            (fp32, in place, skipped without a branch)
//   out[M, H] = rms_normalize(hidden) * gain[H] + shift[H]   (bf16 or fp32)

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <cstdint>
#include <type_traits>

namespace sglang {

struct ResidualAdaRmsNormParams {
  float4* hidden;
  const uint2* branch;
  const float4* gate;
  const float4* gain;
  const float4* shift;
  void* out;
  float eps;
};

template <uint32_t kWidth, typename Out, bool kResidual, bool kUsePDL>
__global__ __launch_bounds__(256) void residual_ada_rmsnorm_kernel(const __grid_constant__ ResidualAdaRmsNormParams p) {
  using namespace device;
  constexpr uint32_t kWarps = 8;
  constexpr uint32_t kThreads = kWarps * kWarpThreads;
  constexpr uint32_t kVecs = kWidth / 4 / kThreads;
  __shared__ float partial[kWarps];
  const uint32_t row = blockIdx.x * (kWidth / 4);
  const auto at = [](uint32_t i) { return i * kThreads + threadIdx.x; };

  // The modulation does not depend on the previous kernel.
  float4 gate[kVecs];
  float4 gain[kVecs];
  float4 shift[kVecs];
#pragma unroll
  for (uint32_t i = 0; i < kVecs; ++i) {
    if constexpr (kResidual) gate[i] = p.gate[at(i)];
    gain[i] = p.gain[at(i)];
    shift[i] = p.shift[at(i)];
  }
  PDLWaitPrimary<kUsePDL>();
  PDLTriggerSecondary<kUsePDL>();

  float4 x[kVecs];
  uint2 add[kVecs];
#pragma unroll
  for (uint32_t i = 0; i < kVecs; ++i) {
    x[i] = p.hidden[row + at(i)];
    if constexpr (kResidual) add[i] = p.branch[row + at(i)];
  }
  const auto lo = [](uint32_t v) { return __uint_as_float(v << 16); };
  const auto hi = [](uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); };
  float sum = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < kVecs; ++i) {
    if constexpr (kResidual) {
      x[i].x += lo(add[i].x) * gate[i].x;
      x[i].y += hi(add[i].x) * gate[i].y;
      x[i].z += lo(add[i].y) * gate[i].z;
      x[i].w += hi(add[i].y) * gate[i].w;
      p.hidden[row + at(i)] = x[i];
    }
    sum += x[i].x * x[i].x + x[i].y * x[i].y + x[i].z * x[i].z + x[i].w * x[i].w;
  }
  sum = warp::reduce_sum(sum);
  if (get_lane_id() == 0) partial[threadIdx.x / kWarpThreads] = sum;
  __syncthreads();
  float total = 0.0f;
#pragma unroll
  for (uint32_t w = 0; w < kWarps; ++w) {
    total += partial[w];
  }
  const float inv = rsqrtf(total * (1.0f / kWidth) + p.eps);
  const auto pack = [](float a, float b) {
    const bf16x2_t v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
  };
#pragma unroll
  for (uint32_t i = 0; i < kVecs; ++i) {
    const float4 y = make_float4(
        x[i].x * inv * gain[i].x + shift[i].x,
        x[i].y * inv * gain[i].y + shift[i].y,
        x[i].z * inv * gain[i].z + shift[i].z,
        x[i].w * inv * gain[i].w + shift[i].w);
    if constexpr (std::is_same_v<Out, float>) {
      static_cast<float4*>(p.out)[row + at(i)] = y;
    } else {
      static_cast<uint2*>(p.out)[row + at(i)] = make_uint2(pack(y.x, y.y), pack(y.z, y.w));
    }
  }
}

template <uint32_t kWidth, typename Out, bool kUsePDL>
void residual_ada_rmsnorm(
    const tvm::ffi::TensorView hidden,
    const tvm::ffi::Optional<tvm::ffi::TensorView> branch,
    const tvm::ffi::Optional<tvm::ffi::TensorView> gate,
    const tvm::ffi::TensorView gain,
    const tvm::ffi::TensorView shift,
    const tvm::ffi::TensorView out,
    const float eps) {
  using namespace host;
  static_assert(kWidth % 1024 == 0);
  auto rows = SymbolicSize{"M"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({rows, kWidth}).with_dtype<float>().with_device(device).ensure_alignment(16).verify(hidden);
  TensorMatcher({rows, kWidth}).with_dtype<Out>().with_device(device).ensure_alignment(4 * sizeof(Out)).verify(out);
  TensorMatcher({kWidth}).with_dtype<float>().with_device(device).ensure_alignment(16).verify(gain).verify(shift);
  CHECK_HOST(branch.has_value() == gate.has_value()) << "branch and gate come together";
  ResidualAdaRmsNormParams p{};
  if (branch.has_value()) {
    TensorMatcher({rows, kWidth}).with_dtype<bf16_t>().with_device(device).ensure_alignment(8).verify(branch.value());
    TensorMatcher({kWidth}).with_dtype<float>().with_device(device).ensure_alignment(16).verify(gate.value());
    p.branch = static_cast<const uint2*>(branch.value().data_ptr());
    p.gate = static_cast<const float4*>(gate.value().data_ptr());
  }
  p.hidden = static_cast<float4*>(hidden.data_ptr());
  p.gain = static_cast<const float4*>(gain.data_ptr());
  p.shift = static_cast<const float4*>(shift.data_ptr());
  p.out = out.data_ptr();
  p.eps = eps;
  const auto kernel = branch.has_value() ? residual_ada_rmsnorm_kernel<kWidth, Out, true, kUsePDL>
                                         : residual_ada_rmsnorm_kernel<kWidth, Out, false, kUsePDL>;
  LaunchKernel(static_cast<uint32_t>(rows.unwrap()), 256, device.unwrap()).config({.use_pdl = kUsePDL})(kernel, p);
}

}  // namespace sglang
