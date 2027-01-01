// Bit-exact register-cached RMSNorm + tanh-gated residual + next-sublayer
// RMSNorm*(1+scale) fusion for LLaDA-Image DiT blocks (cast_x_before_out_mul=true).
//
// Matches sglang/kernels/jit/csrc/elementwise/rmsnorm.cuh reduction order and
// BF16 cast_x_before_out_mul rounding bit-for-bit.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace sglang {
namespace llada_gated_resnorm {

using namespace device;

constexpr uint32_t div_ceil_u32(uint32_t a, uint32_t b) {
  return (a + b - 1) / b;
}

template <int64_t kDim_, uint32_t kVecBytes_>
struct Schedule {
  static constexpr int64_t kDim = kDim_;
  static constexpr uint32_t kVecBytes = kVecBytes_;
  static constexpr uint32_t kVecElems = kVecBytes / sizeof(bf16_t);
  static constexpr uint32_t kPacks = kVecElems / 2;
  static constexpr uint32_t kNumVecs = static_cast<uint32_t>(kDim / kVecElems);
  // Matches _schedule_rmsnorm in python/sglang/kernels/ops/layernorm/norm.py
  static constexpr uint32_t kThreadsPerRow =
      std::min<uint32_t>(256u, div_ceil_u32(div_ceil_u32(kNumVecs, 2u), 32u) * 32u);
  static constexpr uint32_t kWarpsPerRow = div_ceil_u32(kThreadsPerRow, kWarpThreads);
  static constexpr uint32_t kVecsPerThread = div_ceil_u32(kNumVecs, kThreadsPerRow);
  static constexpr bool kAligned = (kVecsPerThread * kThreadsPerRow == kNumVecs);

  static_assert(kDim % kVecElems == 0, "kDim must be divisible by kVecElems");
  static_assert(kThreadsPerRow % kWarpThreads == 0, "kThreadsPerRow must be whole warps");

  SGL_DEVICE static constexpr bool in_bound(uint32_t i, uint32_t tid) {
    if constexpr (kAligned) return true;
    return i * kThreadsPerRow + tid < kNumVecs;
  }
};

template <typename Sched>
SGL_DEVICE float compute_rstd(
    const AlignedVector<bf16x2_t, Sched::kPacks> (&x)[Sched::kVecsPerThread],
    float (&s_partial)[Sched::kWarpsPerRow],
    uint32_t warp_id,
    uint32_t lane_id,
    float eps) {
  constexpr float kInvDim = 1.0f / static_cast<float>(Sched::kDim);
  constexpr bool kMixedFMA = SGL_ARCH_BLACKWELL_OR_GREATER;

  float acc0 = 0.0f;
  float acc1 = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < Sched::kVecsPerThread; ++i) {
#pragma unroll
    for (uint32_t j = 0; j < Sched::kPacks; ++j) {
      if constexpr (kMixedFMA) {
        const auto& e = unpack(x[i][j]);
        acc0 = math::fma_f32_bf16(e[0], e[0], acc0);
        acc1 = math::fma_f32_bf16(e[1], e[1], acc1);
      } else {
        const auto v = cast<fp32x2_t>(x[i][j]);
        acc0 = fmaf(v.x, v.x, acc0);
        acc1 = fmaf(v.y, v.y, acc1);
      }
    }
  }
  float sum = warp::reduce_sum<kWarpThreads>(acc0 + acc1);
  if constexpr (Sched::kWarpsPerRow > 1) {
    if (lane_id == 0) {
      s_partial[warp_id] = sum;
    }
    __syncthreads();
    sum = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < Sched::kWarpsPerRow; ++w) {
      sum += s_partial[w];
    }
  }
  return math::rsqrt(sum * kInvDim + eps);
}

SGL_DEVICE bf16x2_t apply_norm_cast_before_weight(bf16x2_t xv, bf16x2_t wv, float rstd) {
  const auto vf = cast<fp32x2_t>(xv);
  const auto wf = cast<fp32x2_t>(wv);
  const auto nf = cast<fp32x2_t>(cast<bf16x2_t>(fp32x2_t{vf.x * rstd, vf.y * rstd}));
  return cast<bf16x2_t>(fp32x2_t{nf.x * wf.x, nf.y * wf.y});
}

SGL_DEVICE bf16x2_t apply_scale_one_plus(bf16x2_t nv, bf16x2_t sv) {
  const auto nf = cast<fp32x2_t>(nv);
  const auto sf = cast<fp32x2_t>(sv);
  const auto s1 = cast<fp32x2_t>(cast<bf16x2_t>(fp32x2_t{__fadd_rn(1.0f, sf.x), __fadd_rn(1.0f, sf.y)}));
  return cast<bf16x2_t>(fp32x2_t{__fmul_rn(nf.x, s1.x), __fmul_rn(nf.y, s1.y)});
}

template <bool kApplyTanh>
SGL_DEVICE bf16x2_t apply_gate_residual(bf16x2_t nv, bf16x2_t gv, bf16x2_t rv) {
  const auto nf = cast<fp32x2_t>(nv);
  const auto gf = cast<fp32x2_t>(gv);
  const auto rf = cast<fp32x2_t>(rv);
  fp32x2_t tg = gf;
  if constexpr (kApplyTanh) {
    tg = cast<fp32x2_t>(cast<bf16x2_t>(fp32x2_t{::tanhf(gf.x), ::tanhf(gf.y)}));
  }
  const auto prod = cast<fp32x2_t>(cast<bf16x2_t>(fp32x2_t{__fmul_rn(tg.x, nf.x), __fmul_rn(tg.y, nf.y)}));
  return cast<bf16x2_t>(fp32x2_t{__fadd_rn(rf.x, prod.x), __fadd_rn(rf.y, prod.y)});
}

struct NormScaleParams {
  const void* __restrict__ input;
  const void* __restrict__ weight;
  const void* __restrict__ scale;
  void* __restrict__ output;
  int64_t scale_batch_stride;
  int64_t scale_tok_stride;
  uint32_t seq_len;
  uint32_t num_tokens;
  float eps;
};

template <int64_t kDim, uint32_t kVecBytes, bool kUsePDL>
__global__ __launch_bounds__(Schedule<kDim, kVecBytes>::kThreadsPerRow) void norm_scale_kernel(
    const NormScaleParams __grid_constant__ params) {
  using Sched = Schedule<kDim, kVecBytes>;
  using vec_t = AlignedVector<bf16x2_t, Sched::kPacks>;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid / kWarpThreads;
  const uint32_t lane_id = tid % kWarpThreads;
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t batch_idx = row / params.seq_len;
  const int64_t tok_idx = row - batch_idx * params.seq_len;

  __shared__ float s_partial[Sched::kWarpsPerRow];

  vec_t w[Sched::kVecsPerThread];
#pragma unroll
  for (uint32_t i = 0; i < Sched::kVecsPerThread; ++i) {
    if (Sched::in_bound(i, tid)) {
      w[i].load(params.weight, i * Sched::kThreadsPerRow + tid);
    } else {
      w[i].fill(bf16x2_t{});
    }
  }

  PDLWaitPrimary<kUsePDL>();

  const auto x_ptr = assume_global(pointer::offset<bf16_t>(params.input, row * kDim));
  vec_t x[Sched::kVecsPerThread];
#pragma unroll
  for (uint32_t i = 0; i < Sched::kVecsPerThread; ++i) {
    if (Sched::in_bound(i, tid)) {
      x[i].load(x_ptr, i * Sched::kThreadsPerRow + tid);
    } else {
      x[i].fill(bf16x2_t{});
    }
  }

  const float rstd = compute_rstd<Sched>(x, s_partial, warp_id, lane_id, params.eps);

  const int64_t scale_off = batch_idx * params.scale_batch_stride + tok_idx * params.scale_tok_stride;
  const auto scale_ptr = assume_global(pointer::offset<bf16_t>(params.scale, scale_off));
  const auto out_ptr = assume_global(pointer::offset<bf16_t>(params.output, row * kDim));

#pragma unroll
  for (uint32_t i = 0; i < Sched::kVecsPerThread; ++i) {
    if (Sched::in_bound(i, tid)) {
      vec_t s;
      s.load(scale_ptr, i * Sched::kThreadsPerRow + tid);
      vec_t out;
#pragma unroll
      for (uint32_t j = 0; j < Sched::kPacks; ++j) {
        const bf16x2_t nv = apply_norm_cast_before_weight(x[i][j], w[i][j], rstd);
        out[j] = apply_scale_one_plus(nv, s[j]);
      }
      out.store(out_ptr, i * Sched::kThreadsPerRow + tid);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

struct GatedResNormChainParams {
  const void* __restrict__ input;
  const void* __restrict__ residual;
  const void* __restrict__ w_in;
  const void* __restrict__ gate;
  const void* __restrict__ w_next;
  const void* __restrict__ scale_next;
  void* __restrict__ residual_out;
  void* __restrict__ output;
  int64_t gate_batch_stride;
  int64_t gate_tok_stride;
  int64_t scale_batch_stride;
  int64_t scale_tok_stride;
  uint32_t seq_len;
  uint32_t num_tokens;
  float eps;
};

template <int64_t kDim, uint32_t kVecBytes, bool kHasNext, bool kApplyTanh, bool kUsePDL>
__global__ __launch_bounds__(Schedule<kDim, kVecBytes>::kThreadsPerRow) void gated_resnorm_chain_kernel(
    const GatedResNormChainParams __grid_constant__ params) {
  using Sched = Schedule<kDim, kVecBytes>;
  using vec_t = AlignedVector<bf16x2_t, Sched::kPacks>;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid / kWarpThreads;
  const uint32_t lane_id = tid % kWarpThreads;
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t batch_idx = row / params.seq_len;
  const int64_t tok_idx = row - batch_idx * params.seq_len;

  __shared__ float s_partial1[Sched::kWarpsPerRow];
  __shared__ float s_partial2[Sched::kWarpsPerRow];

  vec_t w1[Sched::kVecsPerThread];
#pragma unroll
  for (uint32_t i = 0; i < Sched::kVecsPerThread; ++i) {
    if (Sched::in_bound(i, tid)) {
      w1[i].load(params.w_in, i * Sched::kThreadsPerRow + tid);
    } else {
      w1[i].fill(bf16x2_t{});
    }
  }

  PDLWaitPrimary<kUsePDL>();

  const auto x_ptr = assume_global(pointer::offset<bf16_t>(params.input, row * kDim));
  vec_t x[Sched::kVecsPerThread];
#pragma unroll
  for (uint32_t i = 0; i < Sched::kVecsPerThread; ++i) {
    if (Sched::in_bound(i, tid)) {
      x[i].load(x_ptr, i * Sched::kThreadsPerRow + tid);
    } else {
      x[i].fill(bf16x2_t{});
    }
  }

  const float rstd1 = compute_rstd<Sched>(x, s_partial1, warp_id, lane_id, params.eps);

  const auto res_in_ptr = assume_global(pointer::offset<bf16_t>(params.residual, row * kDim));
  const auto res_out_ptr = assume_global(pointer::offset<bf16_t>(params.residual_out, row * kDim));
  const int64_t gate_off = batch_idx * params.gate_batch_stride + tok_idx * params.gate_tok_stride;
  const auto gate_ptr = assume_global(pointer::offset<bf16_t>(params.gate, gate_off));

  vec_t h[Sched::kVecsPerThread];
#pragma unroll
  for (uint32_t i = 0; i < Sched::kVecsPerThread; ++i) {
    if (Sched::in_bound(i, tid)) {
      vec_t res_v;
      vec_t gate_v;
      res_v.load(res_in_ptr, i * Sched::kThreadsPerRow + tid);
      gate_v.load(gate_ptr, i * Sched::kThreadsPerRow + tid);
#pragma unroll
      for (uint32_t j = 0; j < Sched::kPacks; ++j) {
        const bf16x2_t nv = apply_norm_cast_before_weight(x[i][j], w1[i][j], rstd1);
        h[i][j] = apply_gate_residual<kApplyTanh>(nv, gate_v[j], res_v[j]);
      }
      h[i].store(res_out_ptr, i * Sched::kThreadsPerRow + tid);
    } else {
      h[i].fill(bf16x2_t{});
    }
  }

  if constexpr (kHasNext) {
    const float rstd2 = compute_rstd<Sched>(h, s_partial2, warp_id, lane_id, params.eps);

    const int64_t scale_off = batch_idx * params.scale_batch_stride + tok_idx * params.scale_tok_stride;
    const auto scale_ptr = assume_global(pointer::offset<bf16_t>(params.scale_next, scale_off));
    const auto out_ptr = assume_global(pointer::offset<bf16_t>(params.output, row * kDim));

#pragma unroll
    for (uint32_t i = 0; i < Sched::kVecsPerThread; ++i) {
      if (Sched::in_bound(i, tid)) {
        vec_t w2;
        vec_t s2;
        w2.load(params.w_next, i * Sched::kThreadsPerRow + tid);
        s2.load(scale_ptr, i * Sched::kThreadsPerRow + tid);
        vec_t out;
#pragma unroll
        for (uint32_t j = 0; j < Sched::kPacks; ++j) {
          const bf16x2_t nv2 = apply_norm_cast_before_weight(h[i][j], w2[j], rstd2);
          out[j] = apply_scale_one_plus(nv2, s2[j]);
        }
        out.store(out_ptr, i * Sched::kThreadsPerRow + tid);
      }
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <int64_t kDim, uint32_t kVecBytes, bool kUsePDL>
struct LLaDANormScaleKernel {
  static void
  run(tvm::ffi::TensorView input,
      tvm::ffi::TensorView weight,
      tvm::ffi::TensorView scale,
      tvm::ffi::TensorView output,
      int64_t seq_len,
      int64_t scale_batch_stride,
      int64_t scale_tok_stride,
      double eps) {
    const int64_t num_tokens = input.size(0);
    if (num_tokens == 0) return;
    NormScaleParams params{
        input.data_ptr(),
        weight.data_ptr(),
        scale.data_ptr(),
        output.data_ptr(),
        scale_batch_stride,
        scale_tok_stride,
        static_cast<uint32_t>(seq_len),
        static_cast<uint32_t>(num_tokens),
        static_cast<float>(eps),
    };
    const auto stream = host::LaunchKernel::resolve_device(input.device());
    host::LaunchKernel(dim3(static_cast<uint32_t>(num_tokens)), dim3(Schedule<kDim, kVecBytes>::kThreadsPerRow), stream)
        .enable_pdl(kUsePDL)(norm_scale_kernel<kDim, kVecBytes, kUsePDL>, params);
  }
};

template <int64_t kDim, uint32_t kVecBytes, bool kHasNext, bool kApplyTanh, bool kUsePDL>
struct LLaDAGatedResNormKernel {
  static void
  run(tvm::ffi::TensorView input,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView w_in,
      tvm::ffi::TensorView gate,
      tvm::ffi::TensorView w_next,
      tvm::ffi::TensorView scale_next,
      tvm::ffi::TensorView residual_out,
      tvm::ffi::TensorView output,
      int64_t seq_len,
      int64_t gate_batch_stride,
      int64_t gate_tok_stride,
      int64_t scale_batch_stride,
      int64_t scale_tok_stride,
      double eps) {
    const int64_t num_tokens = input.size(0);
    if (num_tokens == 0) return;
    GatedResNormChainParams params{
        input.data_ptr(),
        residual.data_ptr(),
        w_in.data_ptr(),
        gate.data_ptr(),
        w_next.data_ptr(),
        scale_next.data_ptr(),
        residual_out.data_ptr(),
        output.data_ptr(),
        gate_batch_stride,
        gate_tok_stride,
        scale_batch_stride,
        scale_tok_stride,
        static_cast<uint32_t>(seq_len),
        static_cast<uint32_t>(num_tokens),
        static_cast<float>(eps),
    };
    const auto stream = host::LaunchKernel::resolve_device(input.device());
    host::LaunchKernel(dim3(static_cast<uint32_t>(num_tokens)), dim3(Schedule<kDim, kVecBytes>::kThreadsPerRow), stream)
        .enable_pdl(kUsePDL)(gated_resnorm_chain_kernel<kDim, kVecBytes, kHasNext, kApplyTanh, kUsePDL>, params);
  }
};

}  // namespace llada_gated_resnorm
}  // namespace sglang
