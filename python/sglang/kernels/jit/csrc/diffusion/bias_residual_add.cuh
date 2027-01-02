// Conv bias + residual add in one pass: out = bf16(bf16(y + bias[c]) + h).
//
// For a conv that ran without its bias, this replaces aten's separate bias pass
// (read + write of y) followed by the residual add with one elementwise kernel.
// aten adds bf16 tensors in fp32 and rounds once per op, and so does this kernel,
// so the result is bit-exact against `(y + bias.view(...)) + h`. Two layouts:
// channel innermost ([rows, C], channels_last) and channel outer ([N * C, S],
// NCHW / NCDHW contiguous); the vector never straddles a channel in either.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <algorithm>
#include <cstdint>
#include <limits>

namespace sglang {

namespace bias_residual_add {

constexpr uint32_t kThreads = 256;
constexpr int kVec = 8;  // 16-byte bf16 vectors
constexpr uint32_t kMaxBlocks = 65535;

struct Params {
  bf16_t* out;
  const bf16_t* y;
  const bf16_t* h;
  const bf16_t* bias;
  int64_t numel;
  int64_t channels;
  int64_t spatial;  // elements per (n, c) row in the channel-outer layout
};

/// \tparam kChannelsInner channel is the innermost dim (else outer, [N * C, S])
template <bool kChannelsInner>
__global__ void kernel(const Params __grid_constant__ params) {
  using namespace device;
  using Vec = AlignedVector<bf16_t, kVec>;
  const int64_t vectors = params.numel / kVec;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t v = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; v < vectors; v += stride) {
    const int64_t e = v * kVec;
    Vec y, h, bias, out;
    y.load(params.y + e);
    h.load(params.h + e);
    if constexpr (kChannelsInner) {
      bias.load(params.bias + e % params.channels);
    } else {
      bias.fill(params.bias[(e / params.spatial) % params.channels]);
    }
#pragma unroll
    for (int j = 0; j < kVec; ++j) {
      const float biased = cast<fp32_t>(cast<bf16_t>(__fadd_rn(cast<fp32_t>(y[j]), cast<fp32_t>(bias[j]))));
      out[j] = cast<bf16_t>(__fadd_rn(biased, cast<fp32_t>(h[j])));
    }
    out.store(params.out + e);
  }
}

#if SGL_ARCH_BLACKWELL_OR_GREATER
struct ParamsV256 {
  bf16_t* __restrict__ out;
  const bf16_t* __restrict__ y;
  const bf16_t* __restrict__ h;
  const bf16_t* __restrict__ bias;
  uint32_t vectors;
  device::math::fast_mod_div_u32_t div_primary{1u};   // ch_vecs (inner) or spatial_vecs (outer)
  device::math::fast_mod_div_u32_t div_channels{1u};  // channels (outer only)
};

// Blackwell 256-bit vectorized path: 32B loads/stores (AlignedVector<bf16_t, 16>,
// LDG.E.256 / STG.E.256) with fast_mod_div_u32_t replacing 64-bit integer div/mod.
// Reproduces exact double-rounding semantics of `bf16(bf16(y + bias) + h)`.
template <bool kChannelsInner>
__global__ void __launch_bounds__(kThreads) kernel_v256(const ParamsV256 __grid_constant__ params) {
  using namespace device;
  constexpr int kVec32 = 16;
  using Vec32 = AlignedVector<bf16_t, kVec32>;
  const uint32_t stride = gridDim.x * kThreads;
  for (uint32_t v = blockIdx.x * kThreads + threadIdx.x; v < params.vectors; v += stride) {
    Vec32 yv, hv, ov;
    yv.load(params.y, v);
    hv.load(params.h, v);
    if constexpr (kChannelsInner) {
      const uint32_t q = v / params.div_primary;
      const uint32_t cv = v - q * static_cast<uint32_t>(params.div_primary);
      Vec32 bv;
      bv.load(params.bias, cv);
#pragma unroll
      for (int j = 0; j < kVec32; ++j) {
        const float biased = cast<fp32_t>(cast<bf16_t>(__fadd_rn(cast<fp32_t>(yv[j]), cast<fp32_t>(bv[j]))));
        ov[j] = cast<bf16_t>(__fadd_rn(biased, cast<fp32_t>(hv[j])));
      }
    } else {
      const uint32_t row = v / params.div_primary;
      const uint32_t n = row / params.div_channels;
      const uint32_t c = row - n * static_cast<uint32_t>(params.div_channels);
      const float b_f32 = cast<fp32_t>(params.bias[c]);
#pragma unroll
      for (int j = 0; j < kVec32; ++j) {
        const float biased = cast<fp32_t>(cast<bf16_t>(__fadd_rn(cast<fp32_t>(yv[j]), b_f32)));
        ov[j] = cast<bf16_t>(__fadd_rn(biased, cast<fp32_t>(hv[j])));
      }
    }
    ov.store(params.out, v);
  }
}
#endif

template <bool kChannelsInner>
struct Kernel {
  /// \brief out = bf16(bf16(y + bias[c]) + h) over flat contiguous bf16 tensors.
  /// \param channels C; \param spatial elements per (n, c) row (channel-outer layout only).
  static void
  run(tvm::ffi::TensorView out,
      tvm::ffi::TensorView y,
      tvm::ffi::TensorView h,
      tvm::ffi::TensorView bias,
      int64_t channels,
      int64_t spatial) {
    using namespace host;
    constexpr int64_t kAlign = kVec * static_cast<int64_t>(sizeof(bf16_t));
    auto N = SymbolicSize{"numel"};
    auto C = SymbolicSize{"channels"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({N}).with_dtype<bf16_t>().with_device(device).ensure_alignment(kAlign).verify(out).verify(y).verify(
        h);
    TensorMatcher({C}).with_dtype<bf16_t>().with_device(device).ensure_alignment(kAlign).verify(bias);
    const int64_t numel = N.unwrap();
    CHECK_HOST(C.unwrap() == channels) << "bias has " << C.unwrap() << " entries, expected " << channels;
    CHECK_HOST(numel % kVec == 0) << "numel must be a multiple of " << kVec;
    if constexpr (kChannelsInner) {
      CHECK_HOST(channels % kVec == 0 && numel % channels == 0) << "channels must be a multiple of " << kVec;
    } else {
      CHECK_HOST(spatial % kVec == 0 && numel % (channels * spatial) == 0)
          << "spatial must be a multiple of " << kVec << " and divide numel";
    }
    if (numel == 0) return;

#if SGL_ARCH_BLACKWELL_OR_GREATER
    {
      constexpr int64_t kVec32 = 16;
      const int64_t vectors32 = numel / kVec32;
      bool use_v256 = (numel % kVec32 == 0) && (vectors32 <= (int64_t{1} << 30)) &&
                      (reinterpret_cast<uintptr_t>(out.data_ptr()) % 32u == 0u) &&
                      (reinterpret_cast<uintptr_t>(y.data_ptr()) % 32u == 0u) &&
                      (reinterpret_cast<uintptr_t>(h.data_ptr()) % 32u == 0u);
      if constexpr (kChannelsInner) {
        use_v256 = use_v256 && (channels > 0) && (channels % kVec32 == 0) &&
                   ((channels / kVec32) <= std::numeric_limits<uint32_t>::max()) &&
                   (reinterpret_cast<uintptr_t>(bias.data_ptr()) % 32u == 0u);
      } else {
        use_v256 = use_v256 && (channels > 0) && (channels <= std::numeric_limits<uint32_t>::max()) && (spatial > 0) &&
                   (spatial % kVec32 == 0) && ((spatial / kVec32) <= std::numeric_limits<uint32_t>::max());
      }
      if (use_v256) {
        ParamsV256 v256_params{};
        v256_params.out = static_cast<bf16_t*>(out.data_ptr());
        v256_params.y = static_cast<const bf16_t*>(y.data_ptr());
        v256_params.h = static_cast<const bf16_t*>(h.data_ptr());
        v256_params.bias = static_cast<const bf16_t*>(bias.data_ptr());
        v256_params.vectors = static_cast<uint32_t>(vectors32);
        if constexpr (kChannelsInner) {
          v256_params.div_primary = device::math::fast_mod_div_u32_t(static_cast<uint32_t>(channels / kVec32));
        } else {
          v256_params.div_primary = device::math::fast_mod_div_u32_t(static_cast<uint32_t>(spatial / kVec32));
          v256_params.div_channels = device::math::fast_mod_div_u32_t(static_cast<uint32_t>(channels));
        }
        const auto blocks32 =
            static_cast<uint32_t>(std::min<int64_t>(div_ceil(vectors32, static_cast<int64_t>(kThreads)), kMaxBlocks));
        LaunchKernel(blocks32, kThreads, device.unwrap())(kernel_v256<kChannelsInner>, v256_params);
        return;
      }
    }
#endif

    const auto params = Params{
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .y = static_cast<const bf16_t*>(y.data_ptr()),
        .h = static_cast<const bf16_t*>(h.data_ptr()),
        .bias = static_cast<const bf16_t*>(bias.data_ptr()),
        .numel = numel,
        .channels = channels,
        .spatial = spatial,
    };
    const int64_t vectors = numel / kVec;
    const auto blocks =
        static_cast<uint32_t>(std::min<int64_t>(div_ceil(vectors, static_cast<int64_t>(kThreads)), kMaxBlocks));
    LaunchKernel(blocks, kThreads, device.unwrap())(kernel<kChannelsInner>, params);
  }
};

}  // namespace bias_residual_add

}  // namespace sglang
