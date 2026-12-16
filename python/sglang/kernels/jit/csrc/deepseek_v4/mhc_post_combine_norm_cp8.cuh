#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

// A separate translation unit from mhc_post_combine_norm.cuh on purpose: the
// decode path's module must keep its kernels and its ABI untouched by the CP8
// prefill variant below.
namespace cp8 {

struct MhcCollapseNormCp8Params {
  const bf16_t* __restrict__ slots;     // [8, slot_rows, 5120] CP8 reduce slots, rank-major
  const bf16_t* __restrict__ residual;  // [m, 4, 5120] HC streams
  const float* __restrict__ post;       // [m, 4]
  const float* __restrict__ comb;       // [m, 4, 4], comb[i][o]: stream i feeds output o
  const float* __restrict__ pre;        // [m, 4] the next sublayer's collapse, strided
  const bf16_t* __restrict__ weight;    // [5120] the next sublayer's RMSNorm weight
  bf16_t* __restrict__ residual_out;    // [m, 4, 5120] post-mixed streams
  bf16_t* __restrict__ output;          // [m, 5120] RMSNorm(collapse(streams))
  int64_t slot_stride;                  // elements from slot s to slot s + 1
  int64_t pre_stride_m;
  int64_t pre_stride_k;
  int64_t num_rows;
  float eps;
};

/// \brief Sum the 8 CP slots of a row, post-mix the sum into the HC=4 streams,
///        collapse them with `pre` and RMSNorm the result, in one launch.
///
/// The slot sum repeats `sum_slots` (and the `_mhc_post_cp8_slots_kernel`
/// prologue) element for element: sequential FP32 `__fadd_rn` over slots 0..7 in
/// rank order, rounded to BF16 once. The post-mix, collapse and RMSNorm then
/// repeat `mhc_collapse_norm_kernel<true, ...>` on that sum.
///
/// \tparam kRowsPerCta Rows per CTA; does not change any row's arithmetic.
/// \tparam kLoadGroup  Vector blocks (of 10 per thread) whose loads are issued together.
template <int kRowsPerCta, int kLoadGroup>
__global__ __launch_bounds__(64 * kRowsPerCta) void mhc_collapse_norm_cp8_kernel(
    const MhcCollapseNormCp8Params __grid_constant__ p) {
  using namespace device;
  using V = AlignedVector<bf16x2_t, 4>;
  constexpr int kHidden = 5120;
  constexpr int kThreadsPerRow = 64;
  constexpr int kSlots = 8;
  constexpr int kVecBlocks = kHidden / (8 * kThreadsPerRow);  // 10
  __shared__ float warp_sums[kRowsPerCta][2];

  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const int row_in_cta = tid / kThreadsPerRow;
  const int t = tid % kThreadsPerRow;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kRowsPerCta + row_in_cta;
  const bool live = row < p.num_rows;

  float post[4] = {}, comb[4][4] = {}, pre[4] = {};
  if (live) {
#pragma unroll
    for (int o = 0; o < 4; ++o) {
      pre[o] = p.pre[row * p.pre_stride_m + o * p.pre_stride_k];
      post[o] = p.post[row * 4 + o];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        comb[i][o] = p.comb[row * 16 + i * 4 + o];
    }
  }

  // Loads of a group of vector blocks are issued together, before any store.
  const bf16_t* __restrict__ slot_row = p.slots + row * kHidden;
  const bf16_t* __restrict__ r_row = p.residual + row * 4 * kHidden;
  bf16_t* __restrict__ out_row = p.residual_out + row * 4 * kHidden;
  V collapsed[kVecBlocks];
  float sum = 0.f;
#pragma unroll
  for (int g = 0; g < kVecBlocks; g += kLoadGroup) {
    V x[kLoadGroup], r[kLoadGroup][4];
    if (live) {
#pragma unroll
      for (int j = 0; j < kLoadGroup; ++j) {
        const int64_t vid = t + (g + j) * kThreadsPerRow;  // 8-element vector index within the row
        V slot[kSlots];
#pragma unroll
        for (int s = 0; s < kSlots; ++s)
          slot[s].load(slot_row + s * p.slot_stride, vid);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          auto acc = cast<fp32x2_t>(slot[0][k]);
#pragma unroll
          for (int s = 1; s < kSlots; ++s) {
            const auto value = cast<fp32x2_t>(slot[s][k]);
            acc.x = __fadd_rn(acc.x, value.x);
            acc.y = __fadd_rn(acc.y, value.y);
          }
          x[j][k] = cast<bf16x2_t>(acc);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i)
          r[j][i].load(r_row + i * kHidden, vid);
      }
    }
#pragma unroll
    for (int j = 0; j < kLoadGroup; ++j) {
      const int v = g + j;
      const int64_t vid = t + v * kThreadsPerRow;
      float acc_y[8] = {};
      if (live) {
#pragma unroll
        for (int o = 0; o < 4; ++o) {
          V stream;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const auto xx = cast<fp32x2_t>(x[j][k]);
            const auto r0 = cast<fp32x2_t>(r[j][0][k]);
            const auto r1 = cast<fp32x2_t>(r[j][1][k]);
            const auto r2 = cast<fp32x2_t>(r[j][2][k]);
            const auto r3 = cast<fp32x2_t>(r[j][3][k]);
            float a = __fmaf_rn(post[o], xx.x, __fmul_rn(comb[0][o], r0.x));
            float b = __fmaf_rn(post[o], xx.y, __fmul_rn(comb[0][o], r0.y));
            a = __fmaf_rn(comb[1][o], r1.x, a);
            b = __fmaf_rn(comb[1][o], r1.y, b);
            a = __fmaf_rn(comb[2][o], r2.x, a);
            b = __fmaf_rn(comb[2][o], r2.y, b);
            a = __fmaf_rn(comb[3][o], r3.x, a);
            b = __fmaf_rn(comb[3][o], r3.y, b);
            stream[k] = cast<bf16x2_t>(fp32x2_t{a, b});
          }
          stream.store(out_row + o * kHidden, vid);
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const auto value = cast<fp32x2_t>(stream[k]);
            acc_y[2 * k] = __fmaf_rn(pre[o], value.x, acc_y[2 * k]);
            acc_y[2 * k + 1] = __fmaf_rn(pre[o], value.y, acc_y[2 * k + 1]);
          }
        }
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        collapsed[v][k] = cast<bf16x2_t>(fp32x2_t{acc_y[2 * k], acc_y[2 * k + 1]});
        const auto value = cast<fp32x2_t>(collapsed[v][k]);
        sum = __fmaf_rn(value.x, value.x, sum);
        sum = __fmaf_rn(value.y, value.y, sum);
      }
    }
  }

#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1)
    sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffff, sum, offset));
  if (lane == 0) warp_sums[row_in_cta][t / 32] = sum;
  __syncthreads();
  if (!live) return;
  const float total = __fadd_rn(warp_sums[row_in_cta][0], warp_sums[row_in_cta][1]);
  float inv_rms;
  asm("rsqrt.approx.ftz.f32 %0, %1;"
      : "=f"(inv_rms)
      : "f"(__fadd_rn(__fdiv_rn(total, static_cast<float>(kHidden)), p.eps)));

#pragma unroll
  for (int v = 0; v < kVecBlocks; ++v) {
    const int64_t vid = t + v * kThreadsPerRow;
    V w, out;
    w.load(p.weight, vid);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const auto value = cast<fp32x2_t>(collapsed[v][k]);
      const auto weight = cast<fp32x2_t>(w[k]);
      // FlashInfer scales by (weight + weight_bias) with weight_bias = 0.
      out[k] = cast<bf16x2_t>(fp32x2_t{
          __fmul_rn(__fmul_rn(value.x, inv_rms), __fadd_rn(weight.x, 0.f)),
          __fmul_rn(__fmul_rn(value.y, inv_rms), __fadd_rn(weight.y, 0.f))});
    }
    out.store(p.output + row * kHidden, vid);
  }
}

template <int kRowsPerCta, int kLoadGroup>
struct MhcCollapseNormCp8 {
  static void check_bf16_aligned(std::initializer_list<const void*> ptrs) {
    for (const auto* ptr : ptrs) {
      host::RuntimeCheck(reinterpret_cast<uintptr_t>(ptr) % 16 == 0, "BF16 operands must be 16-byte aligned");
    }
  }

  /// \brief Entry point: `slots` is the [8, slot_rows, 5120] contiguous CP8
  ///        reduce region, whose first `num_tokens` rows carry the sublayer
  ///        output to post-mix.
  static void post_combine_norm(
      tvm::ffi::TensorView slots,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView post,
      tvm::ffi::TensorView comb,
      tvm::ffi::TensorView pre,
      tvm::ffi::TensorView weight,
      tvm::ffi::TensorView residual_out,
      tvm::ffi::TensorView output,
      float eps) {
    using namespace host;
    auto m = SymbolicSize{"num_tokens"};
    auto slot_rows = SymbolicSize{"slot_rows"};
    auto pre_stride_m = SymbolicSize{"pre_stride_m"};
    auto pre_stride_k = SymbolicSize{"pre_stride_k"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    // No with_strides(): the matcher then requires a contiguous slot region, so
    // slot s of a row sits one slot_rows * 5120 block after slot s - 1.
    TensorMatcher({8, slot_rows, 5120}).with_dtype<bf16_t>().with_device(dev).verify(slots);
    TensorMatcher({m, 5120}).with_dtype<bf16_t>().with_device(dev).verify(output);
    TensorMatcher({m, 4, 5120}).with_dtype<bf16_t>().with_device(dev).verify(residual).verify(residual_out);
    TensorMatcher({m, 4}).with_dtype<float>().with_device(dev).verify(post);
    TensorMatcher({m, 4}).with_strides({pre_stride_m, pre_stride_k}).with_dtype<float>().with_device(dev).verify(pre);
    TensorMatcher({m, 4, 4}).with_dtype<float>().with_device(dev).verify(comb);
    TensorMatcher({5120}).with_dtype<bf16_t>().with_device(dev).verify(weight);
    const auto num_rows = static_cast<int64_t>(m.unwrap());
    const auto rows_per_slot = static_cast<int64_t>(slot_rows.unwrap());
    const auto slot_stride = rows_per_slot * 5120;
    RuntimeCheck(num_rows <= rows_per_slot, "CP8 slots are shorter than the posted rows");
    // Every slot is loaded as 16-byte vectors from the checked base pointer.
    RuntimeCheck(slot_stride % 8 == 0, "CP8 slot stride must keep each slot 16-byte aligned");
    check_bf16_aligned(
        {slots.data_ptr(), residual.data_ptr(), weight.data_ptr(), residual_out.data_ptr(), output.data_ptr()});
    const MhcCollapseNormCp8Params params{
        static_cast<const bf16_t*>(slots.data_ptr()),
        static_cast<const bf16_t*>(residual.data_ptr()),
        static_cast<const float*>(post.data_ptr()),
        static_cast<const float*>(comb.data_ptr()),
        static_cast<const float*>(pre.data_ptr()),
        static_cast<const bf16_t*>(weight.data_ptr()),
        static_cast<bf16_t*>(residual_out.data_ptr()),
        static_cast<bf16_t*>(output.data_ptr()),
        slot_stride,
        static_cast<int64_t>(pre_stride_m.unwrap()),
        static_cast<int64_t>(pre_stride_k.unwrap()),
        num_rows,
        eps};
    if (num_rows == 0) return;
    const auto grid = static_cast<uint32_t>((num_rows + kRowsPerCta - 1) / kRowsPerCta);
    LaunchKernel(dim3(grid), dim3(64 * kRowsPerCta), dev.unwrap())(
        mhc_collapse_norm_cp8_kernel<kRowsPerCta, kLoadGroup>, params);
  }
};

}  // namespace cp8

}  // namespace sglang
