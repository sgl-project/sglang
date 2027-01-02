// Bit-exact gated residual + LayerNorm + adaLN modulation for bf16 D=3072.
//
// Reproduces both the eager bf16 gated residual update
//   res_out = round_bf16(residual + round_bf16(update * gate))
// and PyTorch vectorized LayerNorm (128-thread 4-warp Welford tree) followed by
//   out = round_bf16(round_bf16(normed * round_bf16(1 + scale)) + shift).
// Keeps res_out in per-thread registers across pass 1 and pass 2 so pass 2 does
// not re-read res_out from HBM.

#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <cstdint>

namespace sglang {

namespace longcat_gated_resnorm {

constexpr int kThreads = 128;
constexpr int kWarps = kThreads / device::kWarpThreads;
constexpr int kVecElems = 4;

static_assert(kWarps == 4);

struct Params {
  void* output;
  void* residual_out;
  const void* update;
  const void* residual;
  const void* gate;
  const void* scale;
  const void* shift;
  float eps;
};

struct WelfordState {
  float mean;
  float m2;
  float count;
};

SGL_DEVICE float reciprocal_nr(float x) {
  float out;
  asm volatile(
      "{\n\t"
      ".reg .f32 e, e2;\n\t"
      "rcp.approx.f32 %0, %1;\n\t"
      "fma.rn.f32 e, %1, %0, 0fBF800000;\n\t"
      "sub.ftz.f32 e2, 0f80000000, e;\n\t"
      "fma.rn.f32 %0, %0, e2, %0;\n\t"
      "}"
      : "=&f"(out)
      : "f"(x));
  return out;
}

SGL_DEVICE float div_rn(float numerator, float denominator) {
  float out;
  asm volatile("div.rn.f32 %0, %1, %2;" : "=f"(out) : "f"(numerator), "f"(denominator));
  return out;
}

SGL_DEVICE WelfordState welford_push(WelfordState state, float value, float inv_count) {
  const float delta = __fsub_rn(value, state.mean);
  const float mean = __fmaf_rn(delta, inv_count, state.mean);
  const float centered = __fsub_rn(value, mean);
  return WelfordState{mean, __fmaf_rn(delta, centered, state.m2), state.count};
}

SGL_DEVICE WelfordState welford_combine(WelfordState lower, WelfordState upper) {
  const float count = __fadd_rn(upper.count, lower.count);
  if (count <= 0.0f) {
    return WelfordState{0.0f, 0.0f, count};
  }
  const float coefficient = reciprocal_nr(count);
  const float delta = __fsub_rn(lower.mean, upper.mean);
  const float lower_fraction = __fmul_rn(coefficient, lower.count);
  const float delta_squared = __fmul_rn(delta, delta);
  const float upper_fraction = __fmul_rn(upper.count, coefficient);
  const float m2_sum = __fadd_rn(upper.m2, lower.m2);
  const float lower_weighted_mean = __fmul_rn(lower_fraction, lower.mean);
  const float mean = __fmaf_rn(upper.mean, upper_fraction, lower_weighted_mean);
  const float upper_delta_squared = __fmul_rn(upper.count, delta_squared);
  const float m2 = __fmaf_rn(lower_fraction, upper_delta_squared, m2_sum);
  return WelfordState{mean, m2, count};
}

SGL_DEVICE WelfordState warp_welford(WelfordState state, int lane) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const WelfordState upper{
        __shfl_down_sync(0xffffffffu, state.mean, offset),
        __shfl_down_sync(0xffffffffu, state.m2, offset),
        __shfl_down_sync(0xffffffffu, state.count, offset),
    };
    if (lane < offset) {
      state = welford_combine(state, upper);
    }
  }
  return state;
}

template <int kHidden, bool kWriteResidual>
__global__ void kernel(const Params __grid_constant__ params) {
  static_assert(kHidden % (kThreads * kVecElems) == 0);
  constexpr int kIterations = kHidden / (kThreads * kVecElems);
  using namespace device;
  using Vec = AlignedVector<bf16_t, kVecElems>;

  const int tid = threadIdx.x;
  const int lane = tid & int(kWarpThreads - 1);
  const int warp = tid >> 5;
  const int64_t row_offset = int64_t(blockIdx.x) * kHidden;

  WelfordState state{0.0f, 0.0f, 0.0f};
  Vec res_cache[kIterations];

#pragma unroll
  for (int it = 0; it < kIterations; ++it) {
    const int col = it * 512 + tid * kVecElems;
    Vec upd;
    Vec res;
    Vec gate;
    Vec rout;
    upd.load(static_cast<const bf16_t*>(params.update) + row_offset + col);
    res.load(static_cast<const bf16_t*>(params.residual) + row_offset + col);
    gate.load(static_cast<const bf16_t*>(params.gate) + col);
#pragma unroll
    for (int j = 0; j < kVecElems; ++j) {
      const float prod = __bfloat162float(
          __float2bfloat16_rn(__fmul_rn(__bfloat162float(upd[j]), __bfloat162float(gate[j]))));
      const bf16_t r_bf16 = __float2bfloat16_rn(__fadd_rn(__bfloat162float(res[j]), prod));
      rout[j] = r_bf16;
      state.count = __fadd_rn(state.count, 1.0f);
      state = welford_push(state, __bfloat162float(r_bf16), reciprocal_nr(state.count));
    }
    res_cache[it] = rout;
    if constexpr (kWriteResidual) {
      rout.store(static_cast<bf16_t*>(params.residual_out) + row_offset + col);
    }
  }

  state = warp_welford(state, lane);
  __shared__ float smem_mean[kWarps];
  __shared__ float smem_m2[kWarps];
  __shared__ float smem_count[kWarps];
  if (lane == 0) {
    smem_mean[warp] = state.mean;
    smem_m2[warp] = state.m2;
    smem_count[warp] = state.count;
  }
  __syncthreads();
  __shared__ float smem_row_mean;
  __shared__ float smem_row_rstd;
  if (tid == 0) {
    WelfordState w0{smem_mean[0], smem_m2[0], smem_count[0]};
    WelfordState w1{smem_mean[1], smem_m2[1], smem_count[1]};
    WelfordState w2{smem_mean[2], smem_m2[2], smem_count[2]};
    WelfordState w3{smem_mean[3], smem_m2[3], smem_count[3]};
    WelfordState p0 = welford_combine(w0, w2);
    WelfordState p1 = welford_combine(w1, w3);
    WelfordState total = welford_combine(p0, p1);
    smem_row_mean = total.mean;
    smem_row_rstd = rsqrtf(__fadd_rn(div_rn(total.m2, float(kHidden)), params.eps));
  }
  __syncthreads();

  const float row_mean = smem_row_mean;
  const float row_rstd = smem_row_rstd;

#pragma unroll
  for (int it = 0; it < kIterations; ++it) {
    const int col = it * 512 + tid * kVecElems;
    Vec sc;
    Vec sh;
    Vec out;
    sc.load(static_cast<const bf16_t*>(params.scale) + col);
    sh.load(static_cast<const bf16_t*>(params.shift) + col);
    const Vec rout = res_cache[it];
#pragma unroll
    for (int j = 0; j < kVecElems; ++j) {
      const float x = __bfloat162float(rout[j]);
      const float normed = __bfloat162float(
          __float2bfloat16_rn(__fmul_rn(row_rstd, __fsub_rn(x, row_mean))));
      const float one_p_sc = __bfloat162float(
          __float2bfloat16_rn(__fadd_rn(1.0f, __bfloat162float(sc[j]))));
      const float prod = __bfloat162float(__float2bfloat16_rn(__fmul_rn(normed, one_p_sc)));
      out[j] = __float2bfloat16_rn(__fadd_rn(prod, __bfloat162float(sh[j])));
    }
    out.store(static_cast<bf16_t*>(params.output) + row_offset + col);
  }
}

template <int kHidden>
struct Kernel {
  static void run(
      tvm::ffi::TensorView output,
      tvm::ffi::TensorView residual_out,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView update,
      tvm::ffi::TensorView gate,
      tvm::ffi::TensorView scale,
      tvm::ffi::TensorView shift,
      double eps,
      bool write_residual) {
    const int64_t rows = residual.size(0);
    Params params{
        output.data_ptr(),
        residual_out.data_ptr(),
        update.data_ptr(),
        residual.data_ptr(),
        gate.data_ptr(),
        scale.data_ptr(),
        shift.data_ptr(),
        static_cast<float>(eps),
    };
    const DLDevice dev = residual.device();
    if (write_residual) {
      host::LaunchKernel(rows, kThreads, dev)(kernel<kHidden, true>, params);
    } else {
      host::LaunchKernel(rows, kThreads, dev)(kernel<kHidden, false>, params);
    }
  }
};

}  // namespace longcat_gated_resnorm
}  // namespace sglang
