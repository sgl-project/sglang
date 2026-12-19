/// \file gdn_verify_conv.cuh
/// \brief GDN target verify: width-4 causal conv + SiLU over each request's kS (4 or 8) draft
///        tokens, deduplicated conv window and all-accepted state (bit-identical to Triton).

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

namespace gdn_verify_conv {

constexpr int kThreads = 128;

struct Params {
  const uint32_t* x;      // bf16 pairs [rows * kS, dim / 2], row stride s_x pairs
  const uint32_t* w;      // bf16 pairs [dim, 4] as [dim / 2, 4]
  uint32_t* state;        // bf16 pairs [slots, dim, 3] as [slots, 3 dim / 2]
  uint32_t* win;          // bf16 pairs [window rows, dim, kS + 2]
  uint32_t* out;          // bf16 pairs [rows * kS, dim / 2]
  const void* state_idx;  // [rows]
  const void* win_idx;    // [rows]
  int64_t s_x, s_out, s_state, s_win;
  int32_t pairs, pad_slot;
  bool si64, wi64;
};

SGL_DEVICE int64_t load_index(const void* p, const int64_t i, const bool is64) {
  return is64 ? static_cast<const int64_t*>(p)[i] : static_cast<int64_t>(static_cast<const int32_t*>(p)[i]);
}

SGL_DEVICE float lo(const uint32_t v) {
  return __uint_as_float(v << 16);
}

SGL_DEVICE float hi(const uint32_t v) {
  return __uint_as_float(v & 0xffff0000u);
}

SGL_DEVICE uint32_t to_bf(const float x) {
  return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

SGL_DEVICE uint32_t pack(const uint32_t a, const uint32_t b) {
  return a | (b << 16);
}

SGL_DEVICE float tap(const float x, const float w) {
  return lo(to_bf(x * w));
}

SGL_DEVICE uint32_t silu(const float acc) {
  return to_bf(__fdividef(acc, 1.f + __expf(-acc)));
}

template <bool kUsePDL, int kS>
__global__ void __launch_bounds__(kThreads) conv_kernel(const __grid_constant__ Params p) {
  static_assert(kS == 4 || kS == 8, "kS must be 4 or 8");
  const int c = blockIdx.x * kThreads + threadIdx.x;
  const int64_t n = blockIdx.y;
  if (c >= p.pairs) return;
  uint32_t w[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    w[i] = p.w[4 * c + i];
  device::PDLWaitPrimary<kUsePDL>();
  device::PDLTriggerSecondary<kUsePDL>();
  const int64_t slot = load_index(p.state_idx, n, p.si64);
  if (slot == p.pad_slot) return;
  const int64_t wrow = load_index(p.win_idx, n, p.wi64);
  uint32_t* const st = p.state + slot * p.s_state + 3 * c;
  uint32_t s[3], x[kS];
#pragma unroll
  for (int i = 0; i < 3; ++i)
    s[i] = st[i];
#pragma unroll
  for (int t = 0; t < kS; ++t)
    x[t] = p.x[(n * kS + t) * p.s_x + c];
  float col[2][3 + kS];
  col[0][0] = lo(s[0]);
  col[0][1] = hi(s[0]);
  col[0][2] = lo(s[1]);
  col[1][0] = hi(s[1]);
  col[1][1] = lo(s[2]);
  col[1][2] = hi(s[2]);
#pragma unroll
  for (int t = 0; t < kS; ++t) {
    col[0][3 + t] = lo(x[t]);
    col[1][3 + t] = hi(x[t]);
  }
  const float wc[2][4] = {{lo(w[0]), hi(w[0]), lo(w[1]), hi(w[1])}, {lo(w[2]), hi(w[2]), lo(w[3]), hi(w[3])}};
  uint32_t o[2][kS];
#pragma unroll
  for (int e = 0; e < 2; ++e) {
#pragma unroll
    for (int t = 0; t < kS; ++t) {
      // Start from +0 like Triton's zeroed accumulator, so an all -0 sum gives +0.
      float acc = 0.f + tap(col[e][t], wc[e][0]);
      acc += tap(col[e][t + 1], wc[e][1]);
      acc += tap(col[e][t + 2], wc[e][2]);
      acc += tap(col[e][t + 3], wc[e][3]);
      o[e][t] = silu(acc);
    }
  }
#pragma unroll
  for (int t = 0; t < kS; ++t)
    p.out[(n * kS + t) * p.s_out + c] = pack(o[0][t], o[1][t]);
  constexpr int kWinPairs = (kS + 2) / 2;
  // Window entries of channel 2c, then 2c+1: state[1..2], then the kS inputs.
  uint32_t* const wdst = p.win + wrow * p.s_win + (kS + 2) * c;
  wdst[0] = (s[0] >> 16) | (s[1] << 16);
#pragma unroll
  for (int i = 0; i < kS / 2; ++i)
    wdst[1 + i] = (x[2 * i] & 0xffffu) | (x[2 * i + 1] << 16);
  wdst[kWinPairs] = s[2];
#pragma unroll
  for (int i = 0; i < kS / 2; ++i)
    wdst[kWinPairs + 1 + i] = (x[2 * i] >> 16) | (x[2 * i + 1] & 0xffff0000u);
  // New state: the last 3 inputs of channel 2c, then of 2c+1.
  st[0] = (x[kS - 3] & 0xffffu) | (x[kS - 2] << 16);
  st[1] = (x[kS - 1] & 0xffffu) | (x[kS - 3] & 0xffff0000u);
  st[2] = (x[kS - 2] >> 16) | (x[kS - 1] & 0xffff0000u);
}

}  // namespace gdn_verify_conv

/// \brief Host launcher: one thread per bf16 channel pair, one grid row per request.
/// \tparam kUsePDL Launch with programmatic dependent launch.
/// \tparam kS Draft tokens per request (4 or 8).
template <bool kUsePDL, int kS>
struct GdnVerifyConv {
  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView weight,
      const tvm::ffi::TensorView state,
      const tvm::ffi::TensorView window,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView state_idx,
      const tvm::ffi::TensorView win_idx,
      int64_t pad_slot) {
    using namespace host;
    using namespace gdn_verify_conv;
    auto T_ = SymbolicSize{"tokens"};
    auto C_ = SymbolicSize{"dim"};
    auto B_ = SymbolicSize{"rows"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({T_, C_}).with_dtype<bf16_t>().with_device(device).with_strides({-1, 1}).verify(x);
    TensorMatcher({T_, C_}).with_dtype<bf16_t>().with_device(device).with_strides({-1, 1}).verify(out);
    TensorMatcher({C_, 4}).with_dtype<bf16_t>().with_device(device).with_strides({4, 1}).verify(weight);
    TensorMatcher({-1, C_, 3}).with_dtype<bf16_t>().with_device(device).with_strides({-1, 3, 1}).verify(state);
    TensorMatcher({-1, C_, kS + 2})
        .with_dtype<bf16_t>()
        .with_device(device)
        .with_strides({-1, kS + 2, 1})
        .verify(window);
    TensorMatcher({B_}).with_dtype<int32_t, int64_t>().with_device(device).with_strides({1}).verify(state_idx);
    TensorMatcher({B_}).with_dtype<int32_t, int64_t>().with_device(device).with_strides({1}).verify(win_idx);
    const int64_t rows = B_.unwrap();
    const int64_t dim = C_.unwrap();
    RuntimeCheck(T_.unwrap() == rows * kS, "the conv takes kS draft tokens per request");
    RuntimeCheck(dim % 2 == 0, "dim must be even");
    const auto aligned = [](const tvm::ffi::TensorView t) {
      return reinterpret_cast<uintptr_t>(t.data_ptr()) % 4 == 0 && t.stride(0) % 2 == 0;
    };
    RuntimeCheck(
        aligned(x) && aligned(out) && aligned(state) && aligned(window) && aligned(weight),
        "conv operands must be 4-byte aligned per row");
    if (rows == 0) return;
    const auto params = Params{
        .x = static_cast<const uint32_t*>(x.data_ptr()),
        .w = static_cast<const uint32_t*>(weight.data_ptr()),
        .state = static_cast<uint32_t*>(state.data_ptr()),
        .win = static_cast<uint32_t*>(window.data_ptr()),
        .out = static_cast<uint32_t*>(out.data_ptr()),
        .state_idx = state_idx.data_ptr(),
        .win_idx = win_idx.data_ptr(),
        .s_x = x.stride(0) / 2,
        .s_out = out.stride(0) / 2,
        .s_state = state.stride(0) / 2,
        .s_win = window.stride(0) / 2,
        .pairs = static_cast<int32_t>(dim / 2),
        .pad_slot = static_cast<int32_t>(pad_slot),
        .si64 = state_idx.dtype().bits == 64,
        .wi64 = win_idx.dtype().bits == 64,
    };
    const dim3 grid(static_cast<uint32_t>((dim / 2 + kThreads - 1) / kThreads), static_cast<uint32_t>(rows));
    LaunchKernel(grid, kThreads, device.unwrap()).enable_pdl(kUsePDL)(conv_kernel<kUsePDL, kS>, params);
  }
};

}  // namespace sglang
