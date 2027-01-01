#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>

#include <cuda_bf16.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang::ernie_gated_resnorm {

__device__ __forceinline__ float rsqrt_approx_f32(float x) {
  float y;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float round_bf16_f32(float x) {
  return __bfloat162float(__float2bfloat16(x));
}

// Reproduces the exact flashinfer CuTe-DSL RMSNormKernel + aten BF16 modulate
// + residual_gate_add rounding bit-for-bit for D == 64 * TPR (TPR=64 => D=4096,
// TPR=32 => D=2048) while caching the 64 BF16 residual values per thread in
// registers and using 128-bit uint4 vectorized loads/stores.
template <int kHiddenDim, int kTpr, bool kHasGate>
__global__ void __launch_bounds__(kTpr) kernel(
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ update_or_x,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ scale,
    const __nv_bfloat16* __restrict__ shift,
    __nv_bfloat16* __restrict__ res_out,
    __nv_bfloat16* __restrict__ out,
    int64_t seq_len,
    float eps) {
  static_assert(kHiddenDim == 64 * kTpr);
  static_assert(kTpr == 32 || kTpr == 64);

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int64_t batch = row / seq_len;
  const int64_t row_base = row * kHiddenDim;
  const int64_t vec_base = batch * kHiddenDim;
  const int tx = threadIdx.x;

  uint4 x_cache[8];
  float acc = 0.0f;

#pragma unroll
  for (int b = 0; b < 8; ++b) {
    const int col = b * (8 * kTpr) + 8 * tx;
    uint4 x_vec;
    if constexpr (kHasGate) {
      const uint4 r_vec = *reinterpret_cast<const uint4*>(residual + row_base + col);
      const uint4 u_vec = *reinterpret_cast<const uint4*>(update_or_x + row_base + col);
      const uint4 g_vec = __ldg(reinterpret_cast<const uint4*>(gate + vec_base + col));
      const __nv_bfloat16* r_p = reinterpret_cast<const __nv_bfloat16*>(&r_vec);
      const __nv_bfloat16* u_p = reinterpret_cast<const __nv_bfloat16*>(&u_vec);
      const __nv_bfloat16* g_p = reinterpret_cast<const __nv_bfloat16*>(&g_vec);
      __nv_bfloat16* x_p = reinterpret_cast<__nv_bfloat16*>(&x_vec);
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        const float rj = __bfloat162float(r_p[v]);
        const float uj = __bfloat162float(u_p[v]);
        const float gj = __bfloat162float(g_p[v]);
        const float prod = round_bf16_f32(__fmul_rn(gj, uj));
        const __nv_bfloat16 x_bf16 = __float2bfloat16(__fadd_rn(rj, prod));
        x_p[v] = x_bf16;
        const float xj = __bfloat162float(x_bf16);
        acc = __fadd_rn(acc, __fmul_rn(xj, xj));
      }
      *reinterpret_cast<uint4*>(res_out + row_base + col) = x_vec;
    } else {
      x_vec = *reinterpret_cast<const uint4*>(update_or_x + row_base + col);
      const __nv_bfloat16* x_p = reinterpret_cast<const __nv_bfloat16*>(&x_vec);
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        const float xj = __bfloat162float(x_p[v]);
        acc = __fadd_rn(acc, __fmul_rn(xj, xj));
      }
    }
    x_cache[b] = x_vec;
  }

  acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 1));
  acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 2));
  acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 4));
  acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 8));
  acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, 16));

  float sum_sq = acc;
  if constexpr (kTpr == 64) {
    __shared__ float warp_sums[2];
    const int warp_id = tx >> 5;
    if ((tx & 31) == 0) {
      warp_sums[warp_id] = acc;
    }
    __syncthreads();
    sum_sq = __fadd_rn(warp_sums[0], warp_sums[1]);
  }

  const float rcp = rsqrt_approx_f32(__fadd_rn(__fdiv_rn(sum_sq, static_cast<float>(kHiddenDim)), eps));

#pragma unroll
  for (int b = 0; b < 8; ++b) {
    const int col = b * (8 * kTpr) + 8 * tx;
    const __nv_bfloat16* x_p = reinterpret_cast<const __nv_bfloat16*>(&x_cache[b]);
    const uint4 w_vec = __ldg(reinterpret_cast<const uint4*>(weight + col));
    const uint4 sc_vec = __ldg(reinterpret_cast<const uint4*>(scale + vec_base + col));
    const uint4 sh_vec = __ldg(reinterpret_cast<const uint4*>(shift + vec_base + col));
    const __nv_bfloat16* w_p = reinterpret_cast<const __nv_bfloat16*>(&w_vec);
    const __nv_bfloat16* sc_p = reinterpret_cast<const __nv_bfloat16*>(&sc_vec);
    const __nv_bfloat16* sh_p = reinterpret_cast<const __nv_bfloat16*>(&sh_vec);
    uint4 o_vec;
    __nv_bfloat16* o_p = reinterpret_cast<__nv_bfloat16*>(&o_vec);
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const float xin = __bfloat162float(x_p[v]);
      const float w = __bfloat162float(w_p[v]);
      const float sc = __bfloat162float(sc_p[v]);
      const float sh = __bfloat162float(sh_p[v]);
      const float y = round_bf16_f32(__fmul_rn(__fmul_rn(xin, rcp), w));
      const float one_plus = round_bf16_f32(__fadd_rn(1.0f, sc));
      const float prod = round_bf16_f32(__fmul_rn(y, one_plus));
      o_p[v] = __float2bfloat16(__fadd_rn(prod, sh));
    }
    *reinterpret_cast<uint4*>(out + row_base + col) = o_vec;
  }
}

template <int kHiddenDim, int kTpr>
struct Kernel {
  static void run_gated(
      const tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView update,
      const tvm::ffi::TensorView gate,
      const tvm::ffi::TensorView weight,
      const tvm::ffi::TensorView scale,
      const tvm::ffi::TensorView shift,
      const tvm::ffi::TensorView res_out,
      const tvm::ffi::TensorView out,
      int64_t seq_len,
      double eps) {
    using namespace host;
    const auto num_rows = static_cast<uint32_t>(out.shape()[0]);
    if (num_rows == 0) return;
    LaunchKernel(num_rows, kTpr, out.device())(
        kernel<kHiddenDim, kTpr, true>,
        static_cast<const __nv_bfloat16*>(residual.data_ptr()),
        static_cast<const __nv_bfloat16*>(update.data_ptr()),
        static_cast<const __nv_bfloat16*>(gate.data_ptr()),
        static_cast<const __nv_bfloat16*>(weight.data_ptr()),
        static_cast<const __nv_bfloat16*>(scale.data_ptr()),
        static_cast<const __nv_bfloat16*>(shift.data_ptr()),
        static_cast<__nv_bfloat16*>(res_out.data_ptr()),
        static_cast<__nv_bfloat16*>(out.data_ptr()),
        seq_len,
        static_cast<float>(eps));
  }

  static void run_norm(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView weight,
      const tvm::ffi::TensorView scale,
      const tvm::ffi::TensorView shift,
      const tvm::ffi::TensorView out,
      int64_t seq_len,
      double eps) {
    using namespace host;
    const auto num_rows = static_cast<uint32_t>(out.shape()[0]);
    if (num_rows == 0) return;
    LaunchKernel(num_rows, kTpr, out.device())(
        kernel<kHiddenDim, kTpr, false>,
        nullptr,
        static_cast<const __nv_bfloat16*>(x.data_ptr()),
        nullptr,
        static_cast<const __nv_bfloat16*>(weight.data_ptr()),
        static_cast<const __nv_bfloat16*>(scale.data_ptr()),
        static_cast<const __nv_bfloat16*>(shift.data_ptr()),
        nullptr,
        static_cast<__nv_bfloat16*>(out.data_ptr()),
        seq_len,
        static_cast<float>(eps));
  }
};

}  // namespace sglang::ernie_gated_resnorm
