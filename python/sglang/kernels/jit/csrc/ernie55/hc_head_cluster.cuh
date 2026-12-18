// Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/utils.h>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>

#include <cstdint>

namespace sglang::ernie55 {

struct HcHeadClusterConfig {
  static constexpr int kHidden = 4096;
  static constexpr int kMult = 4;
  static constexpr int kRed = kMult + 1;
  static constexpr int kThreads = 128;
  static constexpr int kWarps = kThreads / 32;
  static constexpr int kVec = 4;
};

struct HcHeadClusterParams {
  const bf16_t* __restrict__ x;
  const float* __restrict__ fn;
  const float* __restrict__ hc_scale;
  const float* __restrict__ hc_base;
  bf16_t* __restrict__ y;
  float norm_eps;
  float hc_eps;
};

__device__ __forceinline__ uint32_t hc_smem_u32(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ uint32_t hc_cluster_ctarank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

__device__ __forceinline__ uint32_t hc_mapa(uint32_t addr, uint32_t rank) {
  uint32_t out;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(out) : "r"(addr), "r"(rank));
  return out;
}

__device__ __forceinline__ void hc_st_async_f32(uint32_t addr, float v, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" ::"r"(addr),
               "f"(v),
               "r"(bar)
               : "memory");
}

__device__ __forceinline__ void hc_mbar_init_expect(uint32_t bar, uint32_t tx_bytes) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bar) : "memory");
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void hc_mbar_wait_phase0(uint32_t bar) {
  asm volatile(
      "{\n"
      ".reg .pred P;\n"
      "WAIT_%=:\n"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], 0;\n"
      "@!P bra WAIT_%=;\n"
      "}\n" ::"r"(bar)
      : "memory");
}

__device__ __forceinline__ void hc_fence_mbarrier_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

__device__ __forceinline__ void hc_cluster_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed;" ::: "memory");
}

__device__ __forceinline__ void hc_cluster_wait() {
  asm volatile("barrier.cluster.wait.acquire;" ::: "memory");
}

__device__ __forceinline__ float hc_warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v = v + __shfl_xor_sync(0xffffffffu, v, o);
  }
  return v;
}

template <int kS, bool kUsePDL, bool kEpsOutsideSqrt>
__global__ void __launch_bounds__(HcHeadClusterConfig::kThreads, 1)
    hc_head_cluster_kernel(const HcHeadClusterParams __grid_constant__ p) {
  using Cfg = HcHeadClusterConfig;
  constexpr int kHS = Cfg::kHidden / kS;
  static_assert(kHS == Cfg::kThreads * Cfg::kVec, "one 4-column vector per thread");
  constexpr int kK = Cfg::kMult * Cfg::kHidden;
  constexpr uint32_t kRxBytes = sizeof(float) * kS * Cfg::kRed;

  __shared__ float wp[Cfg::kWarps][Cfg::kRed];
  __shared__ float rx[kS][Cfg::kRed];
  __shared__ alignas(8) uint64_t bar;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int rank = static_cast<int>(hc_cluster_ctarank());
  const int64_t tok = blockIdx.y;
  const int h0 = rank * kHS + tid * Cfg::kVec;
  const uint32_t bar_rx = hc_smem_u32(&bar);

  if (tid == 0) {
    hc_mbar_init_expect(bar_rx, kRxBytes);
    hc_fence_mbarrier_init();
  }
  hc_cluster_arrive_relaxed();

  float4 fr[Cfg::kMult][Cfg::kMult];
#pragma unroll
  for (int j = 0; j < Cfg::kMult; ++j) {
#pragma unroll
    for (int c = 0; c < Cfg::kMult; ++c) {
      fr[j][c] = __ldg(reinterpret_cast<const float4*>(p.fn + static_cast<int64_t>(j) * kK + c * Cfg::kHidden + h0));
    }
  }
  const float scale = __ldg(p.hc_scale);
  float base[Cfg::kMult];
#pragma unroll
  for (int j = 0; j < Cfg::kMult; ++j) {
    base[j] = __ldg(p.hc_base + j);
  }

  device::PDLWaitPrimary<kUsePDL>();

  float xv[Cfg::kMult][Cfg::kVec];
#pragma unroll
  for (int c = 0; c < Cfg::kMult; ++c) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p.x + (tok * Cfg::kMult + c) * Cfg::kHidden + h0);
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    xv[c][0] = a.x;
    xv[c][1] = a.y;
    xv[c][2] = b.x;
    xv[c][3] = b.y;
  }

  float part[Cfg::kRed];
#pragma unroll
  for (int e = 0; e < Cfg::kRed; ++e) {
    part[e] = 0.0f;
  }
#pragma unroll
  for (int c = 0; c < Cfg::kMult; ++c) {
#pragma unroll
    for (int k = 0; k < Cfg::kVec; ++k) {
      part[Cfg::kMult] = fmaf(xv[c][k], xv[c][k], part[Cfg::kMult]);
    }
#pragma unroll
    for (int j = 0; j < Cfg::kMult; ++j) {
      const float4 f = fr[j][c];
      part[j] = fmaf(f.x, xv[c][0], part[j]);
      part[j] = fmaf(f.y, xv[c][1], part[j]);
      part[j] = fmaf(f.z, xv[c][2], part[j]);
      part[j] = fmaf(f.w, xv[c][3], part[j]);
    }
  }
#pragma unroll
  for (int e = 0; e < Cfg::kRed; ++e) {
    const float v = hc_warp_sum(part[e]);
    if (lane == 0) {
      wp[warp][e] = v;
    }
  }
  __syncthreads();
  hc_cluster_wait();

  if (tid < Cfg::kRed * kS) {
    const int e = tid / kS;
    const int dst = tid % kS;
    float v = 0.0f;
#pragma unroll
    for (int w = 0; w < Cfg::kWarps; ++w) {
      v = v + wp[w][e];
    }
    hc_st_async_f32(hc_mapa(hc_smem_u32(&rx[rank][e]), dst), v, hc_mapa(bar_rx, dst));
  }
  device::PDLTriggerSecondary<kUsePDL>();
  hc_mbar_wait_phase0(bar_rx);

  float tot[Cfg::kRed];
#pragma unroll
  for (int e = 0; e < Cfg::kRed; ++e) {
    float v = 0.0f;
#pragma unroll
    for (int r = 0; r < kS; ++r) {
      v = v + rx[r][e];
    }
    tot[e] = v;
  }
  const float mean_sq = tot[Cfg::kMult] / static_cast<float>(kK);
  const float rs = kEpsOutsideSqrt ? (1.0f / (sqrtf(mean_sq) + p.norm_eps)) : rsqrtf(mean_sq + p.norm_eps);
  float pre[Cfg::kMult];
#pragma unroll
  for (int j = 0; j < Cfg::kMult; ++j) {
    const float z = tot[j] * rs * scale + base[j];
    pre[j] = 1.0f / (1.0f + expf(-z)) + p.hc_eps;
  }

  float y[Cfg::kVec];
#pragma unroll
  for (int k = 0; k < Cfg::kVec; ++k) {
    float acc = 0.0f;
#pragma unroll
    for (int c = 0; c < Cfg::kMult; ++c) {
      acc = fmaf(pre[c], xv[c][k], acc);
    }
    y[k] = acc;
  }
  uint2 out;
  *reinterpret_cast<__nv_bfloat162*>(&out.x) = __float22bfloat162_rn(make_float2(y[0], y[1]));
  *reinterpret_cast<__nv_bfloat162*>(&out.y) = __float22bfloat162_rn(make_float2(y[2], y[3]));
  *reinterpret_cast<uint2*>(p.y + tok * Cfg::kHidden + h0) = out;
  hc_cluster_arrive_relaxed();
  hc_cluster_wait();
}

template <int64_t kS, bool kUsePDL, bool kEpsOutsideSqrt>
struct HcHeadClusterKernel {
  using Cfg = HcHeadClusterConfig;
  static constexpr auto kernel = hc_head_cluster_kernel<static_cast<int>(kS), kUsePDL, kEpsOutsideSqrt>;

  static void run(
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView fn,
      tvm::ffi::TensorView hc_scale,
      tvm::ffi::TensorView hc_base,
      tvm::ffi::TensorView y,
      double norm_eps,
      double hc_eps) {
    using namespace host;
    auto device = SymbolicDevice{};
    auto M = SymbolicSize{"num_tokens"};
    device.set_options<kDLCUDA>();
    const int64_t H = Cfg::kHidden;
    const int64_t HC = Cfg::kMult;

    TensorMatcher({M, HC, H}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device).verify(y);
    TensorMatcher({HC, HC * H}).with_dtype<fp32_t>().with_device(device).verify(fn);
    TensorMatcher({int64_t{1}}).with_dtype<fp32_t>().with_device(device).verify(hc_scale);
    TensorMatcher({HC}).with_dtype<fp32_t>().with_device(device).verify(hc_base);

    const int64_t num_tokens = M.unwrap();
    if (num_tokens == 0) return;
    RuntimeCheck(num_tokens <= 65535, "num_tokens exceeds gridDim.y");

    const HcHeadClusterParams params{
        .x = static_cast<const bf16_t*>(x.data_ptr()),
        .fn = static_cast<const float*>(fn.data_ptr()),
        .hc_scale = static_cast<const float*>(hc_scale.data_ptr()),
        .hc_base = static_cast<const float*>(hc_base.data_ptr()),
        .y = static_cast<bf16_t*>(y.data_ptr()),
        .norm_eps = static_cast<float>(norm_eps),
        .hc_eps = static_cast<float>(hc_eps),
    };
    LaunchKernel(dim3(static_cast<uint32_t>(kS), static_cast<uint32_t>(num_tokens), 1), Cfg::kThreads, device.unwrap())
        .config({.use_pdl = kUsePDL, .cluster_dim = dim3(static_cast<uint32_t>(kS), 1, 1)})(kernel, params);
  }
};

}  // namespace sglang::ernie55
