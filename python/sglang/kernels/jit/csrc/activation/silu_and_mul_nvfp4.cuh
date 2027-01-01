// SPDX-License-Identifier: Apache-2.0
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/quantization/nvfp4.cuh>

namespace sglang {

template <int kNumThreads>
__global__ void __launch_bounds__(kNumThreads) dense_silu_nvfp4_kernel(
    const bf16_t* __restrict__ x,
    const float* __restrict__ scale,
    uint64_t* __restrict__ out,
    uint8_t* __restrict__ sf,
    uint32_t rows,
    uint32_t blocks,
    uint32_t data_ctas) {
  using namespace device;
  using namespace nvfp4;
  if (blockIdx.x >= data_ctas) {
    zero_scale_tail<kNumThreads>(sf, rows, blocks, blockIdx.x - data_ctas);
    return;
  }
  const uint32_t idx = blockIdx.x * kNumThreads + threadIdx.x;
  if (idx >= rows * blocks) return;
  const uint32_t row = idx / blocks;
  const uint32_t block = idx % blocks;
  BF16Block gate, up;
  gate.load<SGL_ARCH_BLACKWELL_OR_GREATER>(x, idx + row * blocks);
  up.load<SGL_ARCH_BLACKWELL_OR_GREATER>(x, idx + (row + 1) * blocks);
  const float g = scale[0];
  const float inv = ptx::rcp_approx_ftz(g);
  bf16x2_t amax = cast<bf16x2_t>(fp32x2_t{0.0f, 0.0f});
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    auto a = cast<fp32x2_t>(gate.v[i]);
    auto u = cast<fp32x2_t>(up.v[i]);
    a.x = __fdiv_rn(a.x, 1.0f + __expf(-a.x));
    a.y = __fdiv_rn(a.y, 1.0f + __expf(-a.y));
    // The block maximum must see the rounded activation.
    gate.v[i] = cast<bf16x2_t>(math::mul_f32x2(a, u));
    amax = ptx::max_bf16x2(amax, ptx::abs_bf16x2(gate.v[i]));
  }
  const auto m = cast<fp32x2_t>(amax);
  uint8_t byte;
  out[idx] = quantize_block_bf16(gate, fmaxf(m.x, m.y), g, inv, ptx::rcp_approx_ftz(6.0f), byte);
  sf[scale_offset(row, block, blocks)] = byte;
}

template <int kNumThreads>
void dense_silu_nvfp4(
    tvm::ffi::TensorView x, tvm::ffi::TensorView scale, tvm::ffi::TensorView out, tvm::ffi::TensorView sf) {
  using namespace host;
  auto rows = SymbolicSize{"rows"};
  auto cols = SymbolicSize{"cols"};
  auto dev = SymbolicDevice{};
  TensorMatcher({rows, cols}).with_dtype<bf16_t>().with_device<kDLCUDA>(dev).ensure_alignment(32).verify(x);
  const int64_t m = rows.unwrap(), k = cols.unwrap() / 2;
  RuntimeCheck(cols.unwrap() % 128 == 0 && k > 0 && m > 0 && m <= 65535 && k <= INT32_MAX / m, "Invalid gate/up shape");
  TensorMatcher({1}).with_dtype<float>().with_device(dev).verify(scale);
  TensorMatcher({m, k / 2}).with_dtype<uint8_t>().with_device(dev).ensure_alignment(8).verify(out);
  TensorMatcher({div_ceil(m, int64_t{128}) * 128, k / 16})
      .with_dtype<uint8_t>()
      .with_device(dev)
      .ensure_alignment(4)
      .verify(sf);
  const uint32_t data_ctas = div_ceil(m * (k / 16), kNumThreads);
  const uint32_t tail_ctas = device::nvfp4::scale_tail_ctas(m, k / 16);
  LaunchKernel(data_ctas + tail_ctas, kNumThreads, x.device())(
      dense_silu_nvfp4_kernel<kNumThreads>,
      static_cast<const bf16_t*>(x.data_ptr()),
      static_cast<const float*>(scale.data_ptr()),
      static_cast<uint64_t*>(out.data_ptr()),
      static_cast<uint8_t*>(sf.data_ptr()),
      static_cast<uint32_t>(m),
      static_cast<uint32_t>(k / 16),
      data_ctas);
}
}  // namespace sglang
