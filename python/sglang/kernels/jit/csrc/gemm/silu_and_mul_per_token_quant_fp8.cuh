#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/activation.cuh>
#include <sgl_kernel/cta.cuh>
#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#if SGL_ARCH_HOPPER_OR_GREATER
#include <cooperative_groups.h>
#endif

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

namespace silu_and_mul_per_token_quant_fp8 {

constexpr uint32_t kWarpSize = 32;
constexpr float kFp8Max = device::math::FP8_E4M3_MAX;

SGL_DEVICE uint16_t cvt_fp32x2_to_e4m3x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  uint16_t packed;
  asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(packed) : "f"(lo), "f"(hi));
  return packed;
#else
  lo = fmaxf(fminf(lo, kFp8Max), -kFp8Max);
  hi = fmaxf(fminf(hi, kFp8Max), -kFp8Max);
  fp8_e4m3_t b_lo = static_cast<fp8_e4m3_t>(lo);
  fp8_e4m3_t b_hi = static_cast<fp8_e4m3_t>(hi);
  uint16_t packed;
  reinterpret_cast<uint8_t*>(&packed)[0] = *reinterpret_cast<const uint8_t*>(&b_lo);
  reinterpret_cast<uint8_t*>(&packed)[1] = *reinterpret_cast<const uint8_t*>(&b_hi);
  return packed;
#endif
}

// Register-cached single-CTA per row: holds up to kMaxIters * kVecSize BF16 values in registers
// (ZERO SMEM, ONE global read of gate_up, ONE global write of FP8!).
// For K=28672, kBlockThreads=512, kVecSize=8 -> 7 iters -> 56 bf16 = 28 uint32 regs/thread!
template <uint32_t kBlockThreads, uint32_t kVecSize, uint32_t kMaxIters, bool kUsePDL>
__global__ __launch_bounds__(kBlockThreads) void single_cta_reg_kernel(
    const bf16_t* __restrict__ input,
    fp8_e4m3_t* __restrict__ output_q,
    float* __restrict__ output_s,
    uint32_t hidden_dim) {
  using namespace device;
  using in_vec_t = AlignedVector<bf16_t, kVecSize>;
  using out_vec_t = AlignedVector<uint16_t, kVecSize / 2>;

  const uint32_t row = blockIdx.x;
  const uint32_t num_vecs = hidden_dim / kVecSize;
  const int64_t in_row_base = static_cast<int64_t>(row) * (static_cast<int64_t>(hidden_dim) * 2);
  const int64_t out_row_base = static_cast<int64_t>(row) * hidden_dim;
  const bf16_t* gate_ptr = input + in_row_base;
  const bf16_t* up_ptr = gate_ptr + hidden_dim;
  fp8_e4m3_t* out_ptr = output_q + out_row_base;

  in_vec_t act_cache[kMaxIters];

  PDLWaitPrimary<kUsePDL>();

  float max_val = 0.0f;
#pragma unroll
  for (uint32_t it = 0; it < kMaxIters; ++it) {
    const uint32_t idx = threadIdx.x + it * kBlockThreads;
    if (idx < num_vecs) {
      in_vec_t g_vec, u_vec;
      g_vec.load(gate_ptr, idx);
      u_vec.load(up_ptr, idx);
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        const float g = cast<fp32_t>(g_vec[j]);
        const float u = cast<fp32_t>(u_vec[j]);
        const bf16_t act_bf16 = cast<bf16_t>(activation::silu<true>(g) * u);
        act_cache[it][j] = act_bf16;
        max_val = math::max(max_val, math::abs(cast<fp32_t>(act_bf16)));
      }
    }
  }

  __shared__ float smem_reduce[kWarpSize];
  __shared__ float smem_scale;
  cta::reduce_max(max_val, smem_reduce);
  __syncthreads();
  if (threadIdx.x == 0) {
    const float scale = smem_reduce[0] / kFp8Max;
    smem_scale = scale;
    output_s[row] = scale;
  }
  __syncthreads();
  const float scale = smem_scale;
  const float scale_inv = (scale == 0.0f) ? 0.0f : (1.0f / scale);

#pragma unroll
  for (uint32_t it = 0; it < kMaxIters; ++it) {
    const uint32_t idx = threadIdx.x + it * kBlockThreads;
    if (idx < num_vecs) {
      out_vec_t q_vec;
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; j += 2) {
        const float v0 = cast<fp32_t>(act_cache[it][j]) * scale_inv;
        const float v1 = cast<fp32_t>(act_cache[it][j + 1]) * scale_inv;
        q_vec[j / 2] = cvt_fp32x2_to_e4m3x2(v0, v1);
      }
      q_vec.store(reinterpret_cast<uint16_t*>(out_ptr), idx);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

// Fallback single-CTA kernel for arbitrary K > kMaxIters * kBlockThreads * kVecSize (2-pass).
template <uint32_t kBlockThreads, uint32_t kVecSize, bool kUsePDL>
__global__ __launch_bounds__(kBlockThreads) void single_cta_fallback_kernel(
    const bf16_t* __restrict__ input,
    fp8_e4m3_t* __restrict__ output_q,
    float* __restrict__ output_s,
    uint32_t hidden_dim) {
  using namespace device;
  using in_vec_t = AlignedVector<bf16_t, kVecSize>;
  using out_vec_t = AlignedVector<uint16_t, kVecSize / 2>;

  const uint32_t row = blockIdx.x;
  const uint32_t num_vecs = hidden_dim / kVecSize;
  const int64_t in_row_base = static_cast<int64_t>(row) * (static_cast<int64_t>(hidden_dim) * 2);
  const int64_t out_row_base = static_cast<int64_t>(row) * hidden_dim;
  const bf16_t* gate_ptr = input + in_row_base;
  const bf16_t* up_ptr = gate_ptr + hidden_dim;
  fp8_e4m3_t* out_ptr = output_q + out_row_base;

  PDLWaitPrimary<kUsePDL>();

  float max_val = 0.0f;
  for (uint32_t idx = threadIdx.x; idx < num_vecs; idx += kBlockThreads) {
    in_vec_t g_vec, u_vec;
    g_vec.load(gate_ptr, idx);
    u_vec.load(up_ptr, idx);
#pragma unroll
    for (uint32_t j = 0; j < kVecSize; ++j) {
      const float g = cast<fp32_t>(g_vec[j]);
      const float u = cast<fp32_t>(u_vec[j]);
      const bf16_t act_bf16 = cast<bf16_t>(activation::silu<true>(g) * u);
      max_val = math::max(max_val, math::abs(cast<fp32_t>(act_bf16)));
    }
  }

  __shared__ float smem_reduce[kWarpSize];
  __shared__ float smem_scale;
  cta::reduce_max(max_val, smem_reduce);
  __syncthreads();
  if (threadIdx.x == 0) {
    const float scale = smem_reduce[0] / kFp8Max;
    smem_scale = scale;
    output_s[row] = scale;
  }
  __syncthreads();
  const float scale = smem_scale;
  const float scale_inv = (scale == 0.0f) ? 0.0f : (1.0f / scale);

  for (uint32_t idx = threadIdx.x; idx < num_vecs; idx += kBlockThreads) {
    in_vec_t g_vec, u_vec;
    g_vec.load(gate_ptr, idx);
    u_vec.load(up_ptr, idx);
    out_vec_t q_vec;
#pragma unroll
    for (uint32_t j = 0; j < kVecSize; j += 2) {
      const float g0 = cast<fp32_t>(g_vec[j]);
      const float u0 = cast<fp32_t>(u_vec[j]);
      const float g1 = cast<fp32_t>(g_vec[j + 1]);
      const float u1 = cast<fp32_t>(u_vec[j + 1]);
      const float a0 = cast<fp32_t>(cast<bf16_t>(activation::silu<true>(g0) * u0)) * scale_inv;
      const float a1 = cast<fp32_t>(cast<bf16_t>(activation::silu<true>(g1) * u1)) * scale_inv;
      q_vec[j / 2] = cvt_fp32x2_to_e4m3x2(a0, a1);
    }
    q_vec.store(reinterpret_cast<uint16_t*>(out_ptr), idx);
  }

  PDLTriggerSecondary<kUsePDL>();
}

#if SGL_ARCH_HOPPER_OR_GREATER
// Cooperative Cluster (2 or 4 CTAs per row), 100% register-cached (ZERO SMEM, ONE global read!).
// For K=28672, kClusterSize=2, kBlockThreads=512, kVecSize=8 -> 4 iters -> only 16 uint32 regs/thread!
// For K=28672, kClusterSize=4, kBlockThreads=512, kVecSize=8 -> 2 iters -> only 8 uint32 regs/thread!
template <uint32_t kClusterSize, uint32_t kBlockThreads, uint32_t kVecSize, uint32_t kMaxIters, bool kUsePDL>
__global__ __launch_bounds__(kBlockThreads) __cluster_dims__(kClusterSize, 1, 1) void cluster_cta_reg_kernel(
    const bf16_t* __restrict__ input,
    fp8_e4m3_t* __restrict__ output_q,
    float* __restrict__ output_s,
    uint32_t hidden_dim) {
  using namespace device;
  using in_vec_t = AlignedVector<bf16_t, kVecSize>;
  using out_vec_t = AlignedVector<uint16_t, kVecSize / 2>;

  auto cluster = cooperative_groups::this_cluster();
  const uint32_t rank = cluster.block_rank();
  const uint32_t row = blockIdx.x / kClusterSize;

  const uint32_t num_vecs = hidden_dim / kVecSize;
  const uint32_t vecs_per_rank = (num_vecs + kClusterSize - 1) / kClusterSize;
  const uint32_t v_start = rank * vecs_per_rank;
  const uint32_t v_end = min(v_start + vecs_per_rank, num_vecs);
  const uint32_t local_vecs = (v_end > v_start) ? (v_end - v_start) : 0;

  const int64_t in_row_base = static_cast<int64_t>(row) * (static_cast<int64_t>(hidden_dim) * 2);
  const int64_t out_row_base = static_cast<int64_t>(row) * hidden_dim;
  const bf16_t* gate_ptr = input + in_row_base;
  const bf16_t* up_ptr = gate_ptr + hidden_dim;
  fp8_e4m3_t* out_ptr = output_q + out_row_base;

  in_vec_t act_cache[kMaxIters];

  PDLWaitPrimary<kUsePDL>();

  float max_val = 0.0f;
#pragma unroll
  for (uint32_t it = 0; it < kMaxIters; ++it) {
    const uint32_t lidx = threadIdx.x + it * kBlockThreads;
    if (lidx < local_vecs) {
      const uint32_t gidx = v_start + lidx;
      in_vec_t g_vec, u_vec;
      g_vec.load(gate_ptr, gidx);
      u_vec.load(up_ptr, gidx);
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        const float g = cast<fp32_t>(g_vec[j]);
        const float u = cast<fp32_t>(u_vec[j]);
        const bf16_t act_bf16 = cast<bf16_t>(activation::silu<true>(g) * u);
        act_cache[it][j] = act_bf16;
        max_val = math::max(max_val, math::abs(cast<fp32_t>(act_bf16)));
      }
    }
  }

  __shared__ float smem_reduce[kWarpSize];
  __shared__ float smem_rank_max;
  __shared__ float smem_scale;
  cta::reduce_max(max_val, smem_reduce);
  __syncthreads();
  if (threadIdx.x == 0) {
    smem_rank_max = smem_reduce[0];
  }
  cluster.sync();

  if (threadIdx.x == 0) {
    float row_max = smem_rank_max;
#pragma unroll
    for (uint32_t r = 0; r < kClusterSize; ++r) {
      if (r != rank) {
        const float* peer = cluster.map_shared_rank(&smem_rank_max, r);
        row_max = math::max(row_max, *peer);
      }
    }
    const float scale = row_max / kFp8Max;
    smem_scale = scale;
    if (rank == 0) {
      output_s[row] = scale;
    }
  }
  // Ensure every peer finishes reading our smem_rank_max before any CTA can exit.
  cluster.sync();
  const float scale = smem_scale;
  const float scale_inv = (scale == 0.0f) ? 0.0f : (1.0f / scale);

#pragma unroll
  for (uint32_t it = 0; it < kMaxIters; ++it) {
    const uint32_t lidx = threadIdx.x + it * kBlockThreads;
    if (lidx < local_vecs) {
      const uint32_t gidx = v_start + lidx;
      out_vec_t q_vec;
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; j += 2) {
        const float v0 = cast<fp32_t>(act_cache[it][j]) * scale_inv;
        const float v1 = cast<fp32_t>(act_cache[it][j + 1]) * scale_inv;
        q_vec[j / 2] = cvt_fp32x2_to_e4m3x2(v0, v1);
      }
      q_vec.store(reinterpret_cast<uint16_t*>(out_ptr), gidx);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}
#endif

template <bool kUsePDL>
struct Kernel {
  static void
  run(tvm::ffi::TensorView input, tvm::ffi::TensorView output_q, tvm::ffi::TensorView output_s, int64_t ctas_per_row) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"};
    auto TwoK = SymbolicSize{"two_hidden_dim"};
    auto K = SymbolicSize{"hidden_dim"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M, TwoK}).with_dtype<bf16_t>().with_device(device).verify(input);
    TensorMatcher({M, K}).with_dtype<fp8_e4m3_t>().with_device(device).verify(output_q);
    TensorMatcher({M, 1}).with_dtype<fp32_t>().with_device(device).verify(output_s);

    const uint32_t num_rows = static_cast<uint32_t>(M.unwrap());
    const uint32_t hidden_dim = static_cast<uint32_t>(K.unwrap());
    RuntimeCheck(TwoK.unwrap() == static_cast<int64_t>(hidden_dim) * 2, "input width mismatch");
    RuntimeCheck(hidden_dim % 8 == 0, "hidden_dim must be divisible by 8");
    if (num_rows == 0 || hidden_dim == 0) return;

    const auto dev = device.unwrap();
    constexpr uint32_t kVecSize = 8;
    constexpr uint32_t kBlockThreads = 512;
    const uint32_t num_vecs = hidden_dim / kVecSize;

#if SGL_ARCH_HOPPER_OR_GREATER
    if (ctas_per_row == 2) {
      constexpr uint32_t kCluster = 2;
      const uint32_t vecs_per_rank = div_ceil(num_vecs, kCluster);
      if (vecs_per_rank <= 4 * kBlockThreads) {
        LaunchKernel(num_rows * kCluster, kBlockThreads, dev)
            .config({.use_pdl = kUsePDL, .cluster_dim = dim3{kCluster, 1, 1}})
            .launch(
                cluster_cta_reg_kernel<kCluster, kBlockThreads, kVecSize, 4, kUsePDL>,
                static_cast<const bf16_t*>(input.data_ptr()),
                static_cast<fp8_e4m3_t*>(output_q.data_ptr()),
                static_cast<float*>(output_s.data_ptr()),
                hidden_dim);
        return;
      }
    }
    if (ctas_per_row == 4) {
      constexpr uint32_t kCluster = 4;
      const uint32_t vecs_per_rank = div_ceil(num_vecs, kCluster);
      if (vecs_per_rank <= 2 * kBlockThreads) {
        LaunchKernel(num_rows * kCluster, kBlockThreads, dev)
            .config({.use_pdl = kUsePDL, .cluster_dim = dim3{kCluster, 1, 1}})
            .launch(
                cluster_cta_reg_kernel<kCluster, kBlockThreads, kVecSize, 2, kUsePDL>,
                static_cast<const bf16_t*>(input.data_ptr()),
                static_cast<fp8_e4m3_t*>(output_q.data_ptr()),
                static_cast<float*>(output_s.data_ptr()),
                hidden_dim);
        return;
      }
    }
#endif
    if (num_vecs <= 8 * kBlockThreads) {
      LaunchKernel(num_rows, kBlockThreads, dev)
          .config({.use_pdl = kUsePDL})
          .launch(
              single_cta_reg_kernel<kBlockThreads, kVecSize, 8, kUsePDL>,
              static_cast<const bf16_t*>(input.data_ptr()),
              static_cast<fp8_e4m3_t*>(output_q.data_ptr()),
              static_cast<float*>(output_s.data_ptr()),
              hidden_dim);
    } else {
      LaunchKernel(num_rows, kBlockThreads, dev)
          .config({.use_pdl = kUsePDL})
          .launch(
              single_cta_fallback_kernel<kBlockThreads, kVecSize, kUsePDL>,
              static_cast<const bf16_t*>(input.data_ptr()),
              static_cast<fp8_e4m3_t*>(output_q.data_ptr()),
              static_cast<float*>(output_s.data_ptr()),
              hidden_dim);
    }
  }
};

}  // namespace silu_and_mul_per_token_quant_fp8

}  // namespace sglang
