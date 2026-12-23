#pragma once
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/activation.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <cfloat>

// FlashInfer 0.7.7 requires FLT_MAX before its quantization header.
#include <tensorrt_llm/kernels/quantization_utils.cuh>

namespace sglang {
namespace device::silu_nvfp4 {

constexpr uint32_t kGroups = 19968 / 16;

template <uint32_t Threads>
__global__ void fuse(
    const bf16_t* __restrict__ src,
    const float* __restrict__ scale,
    uint64_t* __restrict__ dst,
    uint8_t* __restrict__ sf,
    uint32_t rows,
    uint32_t items) {
  const auto tid = blockIdx.x * Threads + threadIdx.x;
  if (tid >= items) return;
  if (tid >= rows * kGroups) {
    // Four neighboring scales lie in one word in the 128x4 layout.
    const auto pad = tid - rows * kGroups;
    const auto row = rows + pad / (kGroups / 4);
    const auto col = (pad % (kGroups / 4)) * 4;
    const auto off = tensorrt_llm::kernels::get_sf_out_offset_128x4(row, col, kGroups);
    AlignedVector<uint8_t, 4> zero;
    zero.fill(0);
    zero.store(sf, off / 4);
    return;
  }
  const auto row = tid / kGroups;
  const auto group = tid % kGroups;
  const auto off = tensorrt_llm::kernels::get_sf_out_offset_128x4(row, group, kGroups);
  AlignedVector<bf16_t, 16> gate, up;
  gate.load(src, tid + row * kGroups);
  up.load(src, tid + (row + 1) * kGroups);
  tensorrt_llm::kernels::PackedVec<bf16_t, 16> values;
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    const float x0 = activation::silu<true>(float(gate[2 * i])) * float(up[2 * i]);
    const float x1 = activation::silu<true>(float(gate[2 * i + 1])) * float(up[2 * i + 1]);
    values.elts[i] = __floats2bfloat162_rn(x0, x1);
  }
  dst[tid] = tensorrt_llm::kernels::cvt_warp_fp16_to_fp4<bf16_t, 16, 16, false>(values, *scale, sf + off);
}
}  // namespace device::silu_nvfp4

void silu_nvfp4(
    tvm::ffi::TensorView input, tvm::ffi::TensorView scale, tvm::ffi::TensorView dst, tvm::ffi::TensorView sf) {
  using namespace host;
  constexpr uint32_t Threads = 128;
  constexpr uint32_t kGroups = device::silu_nvfp4::kGroups;
  auto d = SymbolicDevice{};
  d.set_options<kDLCUDA>();
  auto m = SymbolicSize{"tokens"};
  TensorMatcher({m, 2 * 16 * kGroups}).with_dtype<bf16_t>().with_device(d).ensure_alignment(32).verify(input);
  TensorMatcher({1}).with_dtype<float>().with_device(d).verify(scale);
  TensorMatcher({m, 8 * kGroups}).with_dtype<uint8_t>().with_device(d).ensure_alignment(8).verify(dst);
  CHECK_HOST(m.unwrap() > 0 && m.unwrap() <= 65536);
  const uint32_t rows = m.unwrap();
  const uint32_t padded = div_ceil(rows, 128u) * 128;
  TensorMatcher({padded, kGroups}).with_dtype<uint8_t>().with_device(d).ensure_alignment(4).verify(sf);
  const uint32_t items = rows * kGroups + (padded - rows) * (kGroups / 4);
  LaunchKernel(div_ceil(items, Threads), Threads, d.unwrap())(
      device::silu_nvfp4::fuse<Threads>,
      static_cast<const bf16_t*>(input.data_ptr()),
      static_cast<const float*>(scale.data_ptr()),
      static_cast<uint64_t*>(dst.data_ptr()),
      static_cast<uint8_t*>(sf.data_ptr()),
      rows,
      items);
}
}  // namespace sglang
