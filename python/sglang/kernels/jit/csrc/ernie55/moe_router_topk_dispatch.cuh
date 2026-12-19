// Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstdint>

namespace sglang::ernie55 {

struct MoeRouterTopkConfig {
  static constexpr uint32_t kNumExperts = 512u;
  static constexpr uint32_t kNumRouters = 2u;
  static constexpr uint32_t kWarpSize = 32u;
  static constexpr uint32_t kBlockThreads = 128u;
  static constexpr uint32_t kNumWarps = kBlockThreads / kWarpSize;
  static constexpr uint32_t kExpertsPerThread = kNumExperts / kBlockThreads;
};

template <uint32_t kTopK>
struct MoeRouterTopkStage2 {
  static constexpr uint32_t kNumCandidates = MoeRouterTopkConfig::kNumWarps * kTopK;
  static constexpr uint32_t kCandsPerLane =
      (kNumCandidates + MoeRouterTopkConfig::kWarpSize - 1u) / MoeRouterTopkConfig::kWarpSize;
};

struct MoeRouterTopkParams {
  const float* __restrict__ logits;
  const float* __restrict__ bias;
  const float* __restrict__ scale;
  float* __restrict__ weights;
  int32_t* __restrict__ ids;
  int32_t* __restrict__ masked_m;
  int32_t* __restrict__ src2dst;
  uint32_t logits_stride;
  uint32_t m_max;
};

template <uint32_t kTopK, bool kRenormalize, bool kUsePDL>
__global__ __launch_bounds__(128, 8) void moe_router_topk_dispatch_kernel(
    const MoeRouterTopkParams __grid_constant__ params) {
  using namespace device;
  using Cfg = MoeRouterTopkConfig;
  using Stg2 = MoeRouterTopkStage2<kTopK>;
  static_assert(kTopK <= Cfg::kWarpSize, "kTopK must fit in one warp");

  const uint32_t tok = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid / Cfg::kWarpSize;
  const uint32_t lane = tid % Cfg::kWarpSize;

  __shared__ float s_cand_val[Stg2::kNumCandidates];
  __shared__ uint32_t s_cand_idx[Stg2::kNumCandidates];
  __shared__ float s_cand_scr[Stg2::kNumCandidates];
  __shared__ int32_t s_out_idx[kTopK];
  __shared__ float s_out_scr[kTopK];

  const uint32_t e0 = tid * Cfg::kExpertsPerThread;
  const float4 bias_v = reinterpret_cast<const float4*>(params.bias)[tid];

  PDLWaitPrimary<kUsePDL>();

  const float* row = params.logits + static_cast<uint64_t>(tok) * params.logits_stride;
  const float4 r0_v = reinterpret_cast<const float4*>(row)[tid];
  const float4 r1_v = reinterpret_cast<const float4*>(row + Cfg::kNumExperts)[tid];
  const float r0_arr[4] = {r0_v.x, r0_v.y, r0_v.z, r0_v.w};
  const float r1_arr[4] = {r1_v.x, r1_v.y, r1_v.z, r1_v.w};
  const float b_arr[4] = {bias_v.x, bias_v.y, bias_v.z, bias_v.w};

  float bv[Cfg::kExpertsPerThread];
  float sc[Cfg::kExpertsPerThread];
  uint32_t eid[Cfg::kExpertsPerThread];

#pragma unroll
  for (uint32_t r = 0u; r < Cfg::kExpertsPerThread; ++r) {
    eid[r] = e0 + r;
    const float s =
        __fdividef(1.0f, 1.0f + __expf(-r0_arr[r])) +
        __fdividef(1.0f, 1.0f + __expf(-r1_arr[r]));
    sc[r] = s;
    bv[r] = s + b_arr[r];
  }

#pragma unroll
  for (uint32_t k = 0u; k < kTopK; ++k) {
    float lv = bv[0];
    uint32_t li = eid[0];
    float ls = sc[0];
#pragma unroll
    for (uint32_t r = 1u; r < Cfg::kExpertsPerThread; ++r) {
      if (bv[r] > lv) {
        lv = bv[r];
        li = eid[r];
        ls = sc[r];
      }
    }

    const float wmax = warp::reduce<ReductionOp::MAX>(lv);
    const uint32_t cand_i = (lv == wmax) ? li : Cfg::kNumExperts;
    const uint32_t win_i = warp::reduce<ReductionOp::MIN>(cand_i);
    if (li == win_i) {
      const uint32_t dst = warp_id * kTopK + k;
      s_cand_val[dst] = wmax;
      s_cand_idx[dst] = win_i;
      s_cand_scr[dst] = ls;
    }
#pragma unroll
    for (uint32_t r = 0u; r < Cfg::kExpertsPerThread; ++r) {
      if (eid[r] == win_i) {
        bv[r] = -INFINITY;
      }
    }
  }

  __syncthreads();

  if (warp_id == 0u) {
    float cv[Stg2::kCandsPerLane];
    uint32_t ci[Stg2::kCandsPerLane];
    float cs[Stg2::kCandsPerLane];
#pragma unroll
    for (uint32_t r = 0u; r < Stg2::kCandsPerLane; ++r) {
      const uint32_t c = r * Cfg::kWarpSize + lane;
      if (c < Stg2::kNumCandidates) {
        cv[r] = s_cand_val[c];
        ci[r] = s_cand_idx[c];
        cs[r] = s_cand_scr[c];
      } else {
        cv[r] = -INFINITY;
        ci[r] = Cfg::kNumExperts;
        cs[r] = 0.0f;
      }
    }

#pragma unroll
    for (uint32_t k = 0u; k < kTopK; ++k) {
      float lv = cv[0];
      uint32_t li = ci[0];
      float ls = cs[0];
#pragma unroll
      for (uint32_t r = 1u; r < Stg2::kCandsPerLane; ++r) {
        if (cv[r] > lv || (cv[r] == lv && ci[r] < li)) {
          lv = cv[r];
          li = ci[r];
          ls = cs[r];
        }
      }
      const float wmax = warp::reduce<ReductionOp::MAX>(lv);
      const uint32_t cand_i = (lv == wmax) ? li : Cfg::kNumExperts;
      const uint32_t win_i = warp::reduce<ReductionOp::MIN>(cand_i);
      if (li == win_i) {
        s_out_idx[k] = static_cast<int32_t>(win_i);
        s_out_scr[k] = ls;
      }
#pragma unroll
      for (uint32_t r = 0u; r < Stg2::kCandsPerLane; ++r) {
        if (ci[r] == win_i) {
          cv[r] = -INFINITY;
        }
      }
    }
    __syncwarp();

    const int32_t my_id = (lane < kTopK) ? s_out_idx[lane] : 0;
    float my_score = (lane < kTopK) ? s_out_scr[lane] : 0.0f;

    if constexpr (kRenormalize) {
      const float sum = warp::reduce<ReductionOp::SUM>(my_score);
      const float denom = (sum != 0.0f) ? sum : 1.0f;
      my_score = my_score / denom;
    }

    if (lane < kTopK) {
      my_score *= params.scale[my_id];
      const uint64_t out_off = static_cast<uint64_t>(tok) * kTopK + lane;
      params.weights[out_off] = my_score;
      params.ids[out_off] = my_id;
      const int32_t local_pos = atomicAdd(&params.masked_m[my_id], 1);
      params.src2dst[out_off] = my_id * static_cast<int32_t>(params.m_max) + local_pos;
    }
    __threadfence();
  }

  __syncthreads();
  PDLTriggerSecondary<kUsePDL>();
}

template <int64_t kTopK, bool kRenormalize, bool kUsePDL>
struct MoeRouterTopkDispatchKernel {
  static void run(
      tvm::ffi::TensorView logits,
      tvm::ffi::TensorView bias,
      tvm::ffi::TensorView scale,
      tvm::ffi::TensorView weights,
      tvm::ffi::TensorView ids,
      tvm::ffi::TensorView masked_m,
      tvm::ffi::TensorView src2dst,
      int64_t m_max) {
    using namespace host;
    using Cfg = MoeRouterTopkConfig;
    auto device = SymbolicDevice{};
    auto M = SymbolicSize{"num_tokens"};
    auto W = SymbolicSize{"width"};
    auto E = SymbolicSize{"num_experts"};
    auto K = SymbolicSize{"topk"};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, W}).with_dtype<float>().with_device(device).verify(logits);
    TensorMatcher({E}).with_dtype<float>().with_device(device).verify(bias);
    TensorMatcher({E}).with_dtype<float>().with_device(device).verify(scale);
    TensorMatcher({M, K}).with_dtype<float>().with_device(device).verify(weights);
    TensorMatcher({M, K}).with_dtype<int32_t>().with_device(device).verify(ids);
    TensorMatcher({E}).with_dtype<int32_t>().with_device(device).verify(masked_m);
    TensorMatcher({M, K}).with_dtype<int32_t>().with_device(device).verify(src2dst);

    const uint32_t num_tokens = static_cast<uint32_t>(M.unwrap());
    const uint32_t width = static_cast<uint32_t>(W.unwrap());
    const uint32_t num_experts = static_cast<uint32_t>(E.unwrap());
    const uint32_t topk = static_cast<uint32_t>(K.unwrap());
    RuntimeCheck(num_experts == Cfg::kNumExperts, "num_experts must be 512");
    RuntimeCheck(width == Cfg::kNumRouters * Cfg::kNumExperts, "width must be 1024");
    RuntimeCheck(topk == static_cast<uint32_t>(kTopK), "topk mismatch");
    if (num_tokens == 0) return;

    const auto params = MoeRouterTopkParams{
        .logits = static_cast<const float*>(logits.data_ptr()),
        .bias = static_cast<const float*>(bias.data_ptr()),
        .scale = static_cast<const float*>(scale.data_ptr()),
        .weights = static_cast<float*>(weights.data_ptr()),
        .ids = static_cast<int32_t*>(ids.data_ptr()),
        .masked_m = static_cast<int32_t*>(masked_m.data_ptr()),
        .src2dst = static_cast<int32_t*>(src2dst.data_ptr()),
        .logits_stride = static_cast<uint32_t>(logits.stride(0)),
        .m_max = static_cast<uint32_t>(m_max),
    };
    LaunchKernel(num_tokens, Cfg::kBlockThreads, device.unwrap())
        .enable_pdl(kUsePDL)(
            moe_router_topk_dispatch_kernel<static_cast<uint32_t>(kTopK), kRenormalize, kUsePDL>,
            params);
  }
};

}  // namespace sglang::ernie55
