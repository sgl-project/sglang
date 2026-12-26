#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/activation.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#ifndef FLT_MAX
#define FLT_MAX __FLT_MAX__
#endif
#include <tensorrt_llm/kernels/quantization_utils.cuh>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

namespace gelu_tanh_and_mul_nvfp4_quant {

constexpr int kGroupSize = 16;
constexpr int kThreads = 128;

struct Params {
  const void* __restrict__ input;
  const float* __restrict__ global_scale;
  void* __restrict__ fp4_out;
  void* __restrict__ sf_out;
  uint32_t num_rows;
  uint32_t padded_rows;
  uint32_t hidden_dim;  // K (half of input last dim)
  uint32_t scale_cols;  // K / 16 (multiple of 4 since K % 64 == 0)
};

template <bool kUsePDL, bool kFastMath>
__global__ __launch_bounds__(kThreads) void kernel(const __grid_constant__ Params params) {
  using namespace device;
  using Vec = AlignedVector<bf16_t, kGroupSize>;

  const uint32_t row = blockIdx.x;
  const uint32_t group = blockIdx.y * kThreads + threadIdx.x;
  if (group >= params.scale_cols) {
    return;
  }

  auto* sf_out = static_cast<uint8_t*>(params.sf_out);

  if (row < params.num_rows) {
    PDLWaitPrimary<kUsePDL>();

    const int64_t row_base = static_cast<int64_t>(row) * (static_cast<int64_t>(params.hidden_dim) * 2);
    const int64_t col_base = static_cast<int64_t>(group) * kGroupSize;
    const auto* in_ptr = static_cast<const bf16_t*>(params.input);

    Vec gate_vec, up_vec;
    gate_vec.load(in_ptr + row_base + col_base);
    up_vec.load(in_ptr + row_base + params.hidden_dim + col_base);

    tensorrt_llm::kernels::PackedVec<__nv_bfloat16, kGroupSize> quant_vec;
    auto* quant_values = reinterpret_cast<__nv_bfloat16*>(&quant_vec);
#pragma unroll
    for (int i = 0; i < kGroupSize; ++i) {
      const float g = device::cast<fp32_t>(gate_vec[i]);
      const float u = device::cast<fp32_t>(up_vec[i]);
      // Match SGLang GeluAndMul(approximate="tanh") BF16 rounding before NVFP4 quant.
      const float act = device::activation::gelu_tanh<kFastMath>(g) * u;
      quant_values[i] = static_cast<__nv_bfloat16>(device::cast<bf16_t>(act));
    }

    const int64_t scale_offset = tensorrt_llm::kernels::get_sf_out_offset_128x4(row, group, params.scale_cols);
    const float global_scale = params.global_scale[0];
    const uint64_t packed = tensorrt_llm::kernels::cvt_warp_fp16_to_fp4<__nv_bfloat16, kGroupSize, kGroupSize, false>(
        quant_vec, global_scale, sf_out + scale_offset);
    static_cast<uint64_t*>(params.fp4_out)[static_cast<int64_t>(row) * params.scale_cols + group] = packed;
  }

  // Zero-fill trailing 128-row scale padding distributed across gridDim.x rows.
  for (uint32_t pad_row = params.num_rows + row; pad_row < params.padded_rows; pad_row += gridDim.x) {
    const int64_t pad_offset = tensorrt_llm::kernels::get_sf_out_offset_128x4(pad_row, group, params.scale_cols);
    sf_out[pad_offset] = 0;
  }

  if (row < params.num_rows) {
    PDLTriggerSecondary<kUsePDL>();
  }
}

template <bool kUsePDL, bool kFastMath>
struct Kernel {
  static void
  run(tvm::ffi::TensorView input,
      tvm::ffi::TensorView global_scale,
      tvm::ffi::TensorView fp4_out,
      tvm::ffi::TensorView sf_out) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"};
    auto TwoK = SymbolicSize{"two_hidden_dim"};
    auto HalfK = SymbolicSize{"packed_hidden_dim"};
    auto PaddedM = SymbolicSize{"padded_num_tokens"};
    auto ScaleCols = SymbolicSize{"scale_cols"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M, TwoK}).with_dtype<bf16_t>().with_device(device).verify(input);
    TensorMatcher({1}).with_dtype<fp32_t>().with_device(device).verify(global_scale);
    TensorMatcher({M, HalfK}).with_dtype<uint8_t>().with_device(device).verify(fp4_out);
    TensorMatcher({PaddedM, ScaleCols}).with_dtype<uint8_t>().with_device(device).verify(sf_out);

    const uint32_t num_rows = static_cast<uint32_t>(M.unwrap());
    if (num_rows == 0) {
      return;
    }
    const int64_t two_k = TwoK.unwrap();
    RuntimeCheck(two_k % 128 == 0, "input width must be divisible by 128 (K % 64 == 0)");
    const uint32_t hidden_dim = static_cast<uint32_t>(two_k / 2);
    const uint32_t scale_cols = hidden_dim / kGroupSize;
    RuntimeCheck(HalfK.unwrap() == hidden_dim / 2, "fp4_out width mismatch");
    RuntimeCheck(ScaleCols.unwrap() == scale_cols, "sf_out width mismatch");
    const uint32_t padded_rows = div_ceil(num_rows, uint32_t(128)) * 128;
    RuntimeCheck(PaddedM.unwrap() == padded_rows, "sf_out rows must be padded to 128");
    RuntimeCheck(reinterpret_cast<std::uintptr_t>(input.data_ptr()) % 32 == 0, "input must be 32-byte aligned");

    const auto params = Params{
        .input = input.data_ptr(),
        .global_scale = static_cast<const float*>(global_scale.data_ptr()),
        .fp4_out = fp4_out.data_ptr(),
        .sf_out = sf_out.data_ptr(),
        .num_rows = num_rows,
        .padded_rows = padded_rows,
        .hidden_dim = hidden_dim,
        .scale_cols = scale_cols,
    };
    const uint32_t col_tiles = div_ceil(scale_cols, static_cast<uint32_t>(kThreads));
    const uint32_t grid_rows = (num_rows < 32) ? std::min(padded_rows, 32u) : num_rows;
    LaunchKernel(dim3(grid_rows, col_tiles), kThreads, device.unwrap())
        .config({.use_pdl = kUsePDL})(kernel<kUsePDL, kFastMath>, params);
  }
};

}  // namespace gelu_tanh_and_mul_nvfp4_quant

}  // namespace sglang
