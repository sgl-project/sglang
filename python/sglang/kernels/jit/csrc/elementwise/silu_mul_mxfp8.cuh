#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/activation.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/quantization/mxfp8.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

namespace device::silu_mul_mxfp8 {

using device::mxfp8::swizzle_128x4_offset;
using device::mxfp8::ue8m0_scale_from_amax;

}  // namespace device::silu_mul_mxfp8

template <bool kUsePDL>
__global__ void silu_mul_mxfp8_kernel(
    const bf16_t* __restrict__ x,
    fp8_e4m3_t* __restrict__ q,
    uint8_t* __restrict__ scales,
    uint64_t rows,
    uint64_t hidden,
    uint64_t row_stride,
    uint64_t n_groups,
    uint64_t n_col_blocks,
    uint64_t main_blocks) {
  using namespace device;
  using namespace device::silu_mul_mxfp8;

  constexpr uint32_t kVecElems = 8;
  using InVec = AlignedVector<bf16_t, kVecElems>;
  using OutVec = AlignedVector<fp8x2_e4m3_t, kVecElems / 2>;

  const uint64_t vecs_per_row = hidden / kVecElems;
  const uint64_t padded_groups = n_col_blocks * 4;
  const uint64_t padded_rows = ((rows + 127ull) / 128ull) * 128ull;

  if (static_cast<uint64_t>(blockIdx.x) < main_blocks) {
    const uint64_t vec_id = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total_vecs = rows * vecs_per_row;
    const bool valid = vec_id < total_vecs;

    PDLWaitPrimary<kUsePDL>();

    float vals[kVecElems];
    // Start at NaN so fmaxf ignores a NaN alongside finite values (matching
    // tl.max) but keeps an all-NaN group NaN, which maps to scale byte 255.
    float local_max = __int_as_float(0x7FC00000);
    uint64_t row = 0;
    uint64_t vec_in_row = 0;
    if (valid) {
      row = vec_id / vecs_per_row;
      vec_in_row = vec_id - row * vecs_per_row;
      const bf16_t* row_ptr = assume_global(x) + row * row_stride;
      InVec gate, up;
      gate.load(row_ptr, vec_in_row);
      up.load(row_ptr + hidden, vec_in_row);
#pragma unroll
      for (uint32_t i = 0; i < kVecElems; ++i) {
        const float g = cast<fp32_t>(gate[i]);
        const float u = cast<fp32_t>(up[i]);
        // Match the unfused eager chain and the Triton producer: round the
        // activation to bf16 before multiplying by the up projection.
        const bf16_t act_bf16 = cast<bf16_t>(activation::silu<true>(g));
        const bf16_t prod_bf16 = cast<bf16_t>(cast<fp32_t>(act_bf16) * u);
        const float v = cast<fp32_t>(prod_bf16);
        vals[i] = v;
        local_max = fmaxf(local_max, fabsf(v));
      }
    }

    const float amax = warp::reduce_max<4>(local_max);
    float inv_scale = 0.0f;
    const uint8_t sf = ue8m0_scale_from_amax(amax, inv_scale);

    if (valid) {
      OutVec out;
#pragma unroll
      for (uint32_t i = 0; i < kVecElems / 2; ++i) {
        out[i] = fp8x2_e4m3_t{fp32x2_t{vals[2 * i] * inv_scale, vals[2 * i + 1] * inv_scale}};
      }
      out.store(q, vec_id);
      if ((vec_in_row & 3ull) == 0ull) {
        const uint64_t group = vec_in_row >> 2;
        scales[swizzle_128x4_offset(row, group, n_col_blocks)] = sf;
        if (group + 1 == n_groups) {
          for (uint64_t pg = n_groups; pg < padded_groups; ++pg) {
            scales[swizzle_128x4_offset(row, pg, n_col_blocks)] = 0u;
          }
        }
      }
    }

    PDLTriggerSecondary<kUsePDL>();
  } else {
    const uint64_t tail_id = (static_cast<uint64_t>(blockIdx.x) - main_blocks) * blockDim.x + threadIdx.x;
    const uint64_t tail_rows = padded_rows - rows;
    if (tail_id < tail_rows * padded_groups) {
      const uint64_t r = rows + (tail_id / padded_groups);
      const uint64_t g = tail_id % padded_groups;
      scales[swizzle_128x4_offset(r, g, n_col_blocks)] = 0u;
    }
    PDLTriggerSecondary<kUsePDL>();
  }
}

template <bool kUsePDL>
void silu_mul_mxfp8(tvm::ffi::TensorView x, tvm::ffi::TensorView q, tvm::ffi::TensorView scales) {
  using namespace host;

  auto M = SymbolicSize{"num_rows"};
  auto TwoK = SymbolicSize{"two_hidden"};
  auto K = SymbolicSize{"hidden"};
  auto S = SymbolicSize{"scale_bytes"};
  auto stride_x = SymbolicSize{"stride_x"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();

  TensorMatcher({M, TwoK}).with_dtype<bf16_t>().with_device(device).with_strides({stride_x, 1}).verify(x);
  TensorMatcher({M, K}).with_dtype<fp8_e4m3_t>().with_device(device).verify(q);
  TensorMatcher({S}).with_dtype<uint8_t>().with_device(device).verify(scales);

  const uint64_t rows = static_cast<uint64_t>(M.unwrap());
  const uint64_t hidden = static_cast<uint64_t>(K.unwrap());
  const uint64_t row_stride = static_cast<uint64_t>(x.stride(0));
  CHECK_HOST(static_cast<uint64_t>(TwoK.unwrap()) == hidden * 2);
  CHECK_HOST(hidden % 32 == 0) << "silu_mul_mxfp8: hidden " << hidden << " must be divisible by 32";
  CHECK_HOST(row_stride % 8 == 0) << "silu_mul_mxfp8: row stride must be 16-byte aligned";
  if (rows == 0) return;

  const uint64_t n_groups = hidden / 32;
  const uint64_t n_col_blocks = div_ceil(n_groups, static_cast<uint64_t>(4));
  const uint64_t padded_rows = div_ceil(rows, static_cast<uint64_t>(128)) * 128;
  const uint64_t expected_scales = padded_rows * n_col_blocks * 4;
  CHECK_HOST(static_cast<uint64_t>(S.unwrap()) == expected_scales);

  constexpr uint32_t kBlockSize = 256;
  const uint64_t total_vecs = rows * (hidden / 8);
  const uint64_t main_blocks = div_ceil(total_vecs, static_cast<uint64_t>(kBlockSize));
  const uint64_t tail_elems = (padded_rows - rows) * (n_col_blocks * 4);
  const uint64_t tail_blocks = div_ceil(tail_elems, static_cast<uint64_t>(kBlockSize));
  const uint64_t grid = main_blocks + tail_blocks;
  CHECK_HOST(grid <= 0x7FFFFFFFull);

  LaunchKernel(static_cast<uint32_t>(grid), kBlockSize, device.unwrap())
      .enable_pdl(kUsePDL)(
          silu_mul_mxfp8_kernel<kUsePDL>,
          static_cast<const bf16_t*>(x.data_ptr()),
          static_cast<fp8_e4m3_t*>(q.data_ptr()),
          static_cast<uint8_t*>(scales.data_ptr()),
          rows,
          hidden,
          row_stride,
          n_groups,
          n_col_blocks,
          main_blocks);
}

}  // namespace sglang
