// Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/deepseek_v4/fp8_utils.cuh>
#include <sgl_kernel/math.cuh>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstdint>

namespace sglang::ernie55 {

struct MoeRmsSituConcatConfig {
  static constexpr uint32_t kGroupSize = 32u;
  static constexpr uint32_t kVecElems = 8u;
  static constexpr uint32_t kThreadsPerGroup = kGroupSize / kVecElems;
  static constexpr uint32_t kBlockThreads = 256u;
  static constexpr uint32_t kNumWarps = kBlockThreads / 32u;
};

struct MoeRmsSituConcatParams {
  const bf16_t* __restrict__ routed_latent;
  const bf16_t* __restrict__ norm_weight;
  const bf16_t* __restrict__ fc1_shared;
  fp8_e4m3_t* __restrict__ out_q;
  uint8_t* __restrict__ out_sf;
  int32_t* __restrict__ reset_masked_m;
  uint32_t reset_masked_m_len;
  uint32_t num_tokens;
  uint32_t latent_dim;
  uint32_t k_offset;
  uint32_t latent_shard;
  uint32_t fc1_shared_stride;
  uint32_t shared_col_offset;
  uint32_t shared_d;
  uint32_t out_dim;
  uint32_t sf_rows;
  float eps;
  float beta;
  float linear_beta;
};

__device__ __forceinline__ uint32_t sfatom_offset(
    uint32_t row, uint32_t group_id, uint32_t num_k_tiles) {
  const uint32_t n_local = row % 128u;
  return ((row / 128u) * num_k_tiles + (group_id / 4u)) * 512u + (n_local % 32u) * 16u +
         (n_local / 32u) * 4u + (group_id % 4u);
}

template <bool kUsePDL>
__global__ __launch_bounds__(256, 2) void moe_rmsnorm_situ_concat_quant_kernel(
    const MoeRmsSituConcatParams __grid_constant__ params) {
  using namespace device;
  using Cfg = MoeRmsSituConcatConfig;
  using deepseek_v4::fp8::cast_to_ue8m0;
  using deepseek_v4::fp8::pack_fp8;
  using InputVec = AlignedVector<bf16x2_t, Cfg::kVecElems / 2>;
  using OutputVec = AlignedVector<fp8x2_e4m3_t, Cfg::kVecElems / 2>;

  const uint32_t tok = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t num_groups = params.out_dim / Cfg::kGroupSize;
  const uint32_t num_k_tiles = num_groups / 4u;

  for (uint32_t r = params.num_tokens + tok; r < params.sf_rows; r += params.num_tokens) {
    for (uint32_t g = tid; g < num_groups; g += Cfg::kBlockThreads) {
      params.out_sf[sfatom_offset(r, g, num_k_tiles)] = 0u;
    }
  }

  PDLWaitPrimary<kUsePDL>();

  if (tok == 0u && params.reset_masked_m != nullptr) {
    for (uint32_t e = tid; e < params.reset_masked_m_len; e += Cfg::kBlockThreads) {
      params.reset_masked_m[e] = 0;
    }
  }

  const bf16_t* routed_row = params.routed_latent + static_cast<uint64_t>(tok) * params.latent_dim;
  float sum_sq = 0.0f;
  const uint32_t latent_vecs = params.latent_dim / Cfg::kVecElems;

  InputVec first_vec;
  float first_vals[Cfg::kVecElems];
  const bool single_pass = (latent_vecs == Cfg::kBlockThreads);
  if (single_pass) {
    first_vec.load(routed_row, tid);
#pragma unroll
    for (uint32_t i = 0; i < Cfg::kVecElems / 2; ++i) {
      const auto [v0, v1] = cast<fp32x2_t>(first_vec[i]);
      first_vals[2 * i + 0] = v0;
      first_vals[2 * i + 1] = v1;
      sum_sq += v0 * v0 + v1 * v1;
    }
  } else {
    for (uint32_t v = tid; v < latent_vecs; v += Cfg::kBlockThreads) {
      InputVec vec;
      vec.load(routed_row, v);
#pragma unroll
      for (uint32_t i = 0; i < Cfg::kVecElems / 2; ++i) {
        const auto [v0, v1] = cast<fp32x2_t>(vec[i]);
        sum_sq += v0 * v0 + v1 * v1;
      }
    }
  }

  __shared__ float s_warp[Cfg::kNumWarps];
  sum_sq = warp::reduce_sum(sum_sq);
  const uint32_t warp_id = tid / 32u;
  const uint32_t lane = tid % 32u;
  if (lane == 0u) {
    s_warp[warp_id] = sum_sq;
  }
  __syncthreads();
  float block_sum = (lane < Cfg::kNumWarps) ? s_warp[lane] : 0.0f;
  block_sum = warp::reduce_sum(block_sum);
  const float inv_rms = rsqrtf(block_sum / static_cast<float>(params.latent_dim) + params.eps);

  fp8_e4m3_t* out_q_row = params.out_q + static_cast<uint64_t>(tok) * params.out_dim;
  const uint32_t shard_vecs = params.latent_shard / Cfg::kVecElems;
  const uint32_t k_off_vecs = params.k_offset / Cfg::kVecElems;

  if (single_pass) {
    if (tid >= k_off_vecs && tid < k_off_vecs + shard_vecs) {
      const uint32_t local_v = tid - k_off_vecs;
      InputVec w_vec;
      w_vec.load(params.norm_weight, tid);
      float vals[Cfg::kVecElems];
      float local_max = 0.0f;
#pragma unroll
      for (uint32_t i = 0; i < Cfg::kVecElems / 2; ++i) {
        const auto [w0, w1] = cast<fp32x2_t>(w_vec[i]);
        const float r0 = first_vals[2 * i + 0] * inv_rms * w0;
        const float r1 = first_vals[2 * i + 1] * inv_rms * w1;
        vals[2 * i + 0] = r0;
        vals[2 * i + 1] = r1;
        local_max = fmaxf(local_max, fmaxf(fabsf(r0), fabsf(r1)));
      }
      local_max = warp::reduce_max<Cfg::kThreadsPerGroup>(local_max);
      const float absmax = fmaxf(local_max, 1e-10f);
      const uint32_t ue8m0_exp = cast_to_ue8m0(absmax / math::FP8_E4M3_MAX);
      const float inv_scale = __uint_as_float((254u - ue8m0_exp) << 23);
      OutputVec q_vec;
#pragma unroll
      for (uint32_t i = 0; i < Cfg::kVecElems / 2; ++i) {
        q_vec[i] = pack_fp8(vals[2 * i + 0] * inv_scale, vals[2 * i + 1] * inv_scale);
      }
      q_vec.store(out_q_row, local_v);
      if ((local_v % Cfg::kThreadsPerGroup) == 0u) {
        const uint32_t g = local_v / Cfg::kThreadsPerGroup;
        params.out_sf[sfatom_offset(tok, g, num_k_tiles)] = static_cast<uint8_t>(ue8m0_exp);
      }
    }
  } else {
    for (uint32_t local_v = tid; local_v < shard_vecs; local_v += Cfg::kBlockThreads) {
      const uint32_t src_v = k_off_vecs + local_v;
      InputVec x_vec;
      InputVec w_vec;
      x_vec.load(routed_row, src_v);
      w_vec.load(params.norm_weight, src_v);
      float vals[Cfg::kVecElems];
      float local_max = 0.0f;
#pragma unroll
      for (uint32_t i = 0; i < Cfg::kVecElems / 2; ++i) {
        const auto [x0, x1] = cast<fp32x2_t>(x_vec[i]);
        const auto [w0, w1] = cast<fp32x2_t>(w_vec[i]);
        const float r0 = x0 * inv_rms * w0;
        const float r1 = x1 * inv_rms * w1;
        vals[2 * i + 0] = r0;
        vals[2 * i + 1] = r1;
        local_max = fmaxf(local_max, fmaxf(fabsf(r0), fabsf(r1)));
      }
      local_max = warp::reduce_max<Cfg::kThreadsPerGroup>(local_max);
      const float absmax = fmaxf(local_max, 1e-10f);
      const uint32_t ue8m0_exp = cast_to_ue8m0(absmax / math::FP8_E4M3_MAX);
      const float inv_scale = __uint_as_float((254u - ue8m0_exp) << 23);
      OutputVec q_vec;
#pragma unroll
      for (uint32_t i = 0; i < Cfg::kVecElems / 2; ++i) {
        q_vec[i] = pack_fp8(vals[2 * i + 0] * inv_scale, vals[2 * i + 1] * inv_scale);
      }
      q_vec.store(out_q_row, local_v);
      if ((local_v % Cfg::kThreadsPerGroup) == 0u) {
        const uint32_t g = local_v / Cfg::kThreadsPerGroup;
        params.out_sf[sfatom_offset(tok, g, num_k_tiles)] = static_cast<uint8_t>(ue8m0_exp);
      }
    }
  }

  const bf16_t* shared_row =
      params.fc1_shared + static_cast<uint64_t>(tok) * params.fc1_shared_stride +
      params.shared_col_offset;
  const uint32_t shared_vecs = params.shared_d / Cfg::kVecElems;
  const uint32_t shared_group_off = params.latent_shard / Cfg::kGroupSize;
  const float inv_beta = 1.0f / params.beta;
  const bool has_lin_beta = (params.linear_beta != 0.0f);
  const float inv_lin_beta = has_lin_beta ? (1.0f / params.linear_beta) : 0.0f;

  for (uint32_t sv = tid; sv < shared_vecs; sv += Cfg::kBlockThreads) {
    InputVec g_vec;
    InputVec u_vec;
    g_vec.load(shared_row, 2u * sv);
    u_vec.load(shared_row, 2u * sv + 1u);
    float vals[Cfg::kVecElems];
    float local_max = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < Cfg::kVecElems / 2; ++i) {
      const auto [g0, g1] = cast<fp32x2_t>(g_vec[i]);
      const auto [u0, u1] = cast<fp32x2_t>(u_vec[i]);
      const float ga0 = params.beta * tanhf(g0 * inv_beta) * (1.0f / (1.0f + expf(-g0)));
      const float ga1 = params.beta * tanhf(g1 * inv_beta) * (1.0f / (1.0f + expf(-g1)));
      const float ua0 = has_lin_beta ? (params.linear_beta * tanhf(u0 * inv_lin_beta)) : u0;
      const float ua1 = has_lin_beta ? (params.linear_beta * tanhf(u1 * inv_lin_beta)) : u1;
      const float r0 = ga0 * ua0;
      const float r1 = ga1 * ua1;
      vals[2 * i + 0] = r0;
      vals[2 * i + 1] = r1;
      local_max = fmaxf(local_max, fmaxf(fabsf(r0), fabsf(r1)));
    }
    local_max = warp::reduce_max<Cfg::kThreadsPerGroup>(local_max);
    const float absmax = fmaxf(local_max, 1e-10f);
    const uint32_t ue8m0_exp = cast_to_ue8m0(absmax / math::FP8_E4M3_MAX);
    const float inv_scale = __uint_as_float((254u - ue8m0_exp) << 23);
    OutputVec q_vec;
#pragma unroll
    for (uint32_t i = 0; i < Cfg::kVecElems / 2; ++i) {
      q_vec[i] = pack_fp8(vals[2 * i + 0] * inv_scale, vals[2 * i + 1] * inv_scale);
    }
    q_vec.store(out_q_row + params.latent_shard, sv);
    if ((sv % Cfg::kThreadsPerGroup) == 0u) {
      const uint32_t g = shared_group_off + sv / Cfg::kThreadsPerGroup;
      params.out_sf[sfatom_offset(tok, g, num_k_tiles)] = static_cast<uint8_t>(ue8m0_exp);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL>
struct MoeRmsSituConcatQuantKernel {
  static void run(
      tvm::ffi::TensorView routed_latent,
      tvm::ffi::TensorView norm_weight,
      tvm::ffi::TensorView fc1_shared,
      tvm::ffi::TensorView out_q,
      tvm::ffi::TensorView out_sf,
      tvm::ffi::TensorView reset_masked_m,
      int64_t reset_len,
      int64_t k_offset,
      int64_t latent_shard,
      int64_t shared_col_offset,
      int64_t shared_d,
      double eps,
      double beta,
      double linear_beta) {
    using namespace host;
    using Cfg = MoeRmsSituConcatConfig;
    auto device = SymbolicDevice{};
    auto M = SymbolicSize{"num_tokens"};
    auto L = SymbolicSize{"latent_dim"};
    auto FS = SymbolicSize{"fc1_shared_cols"};
    auto OD = SymbolicSize{"out_dim"};
    auto SFR = SymbolicSize{"sf_rows"};
    auto NG = SymbolicSize{"num_groups"};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, L}).with_dtype<bf16_t>().with_device(device).verify(routed_latent);
    TensorMatcher({L}).with_dtype<bf16_t>().with_device(device).verify(norm_weight);
    TensorMatcher({M, FS}).with_dtype<bf16_t>().with_device(device).verify(fc1_shared);
    TensorMatcher({M, OD}).with_dtype<fp8_e4m3_t>().with_device(device).verify(out_q);
    TensorMatcher({SFR, NG}).with_dtype<uint8_t>().with_device(device).verify(out_sf);

    const uint32_t num_tokens = static_cast<uint32_t>(M.unwrap());
    const uint32_t latent_dim = static_cast<uint32_t>(L.unwrap());
    const uint32_t out_dim = static_cast<uint32_t>(OD.unwrap());
    const uint32_t sf_rows = static_cast<uint32_t>(SFR.unwrap());
    RuntimeCheck(out_dim == static_cast<uint32_t>(latent_shard + shared_d), "out_dim mismatch");
    RuntimeCheck(out_dim % 128u == 0u, "out_dim must be divisible by 128");
    RuntimeCheck(latent_shard % 32u == 0u && shared_d % 32u == 0u, "shards must be divisible by 32");
    if (num_tokens == 0) return;

    const auto params = MoeRmsSituConcatParams{
        .routed_latent = static_cast<const bf16_t*>(routed_latent.data_ptr()),
        .norm_weight = static_cast<const bf16_t*>(norm_weight.data_ptr()),
        .fc1_shared = static_cast<const bf16_t*>(fc1_shared.data_ptr()),
        .out_q = static_cast<fp8_e4m3_t*>(out_q.data_ptr()),
        .out_sf = static_cast<uint8_t*>(out_sf.data_ptr()),
        .reset_masked_m = (reset_len > 0) ? static_cast<int32_t*>(reset_masked_m.data_ptr()) : nullptr,
        .reset_masked_m_len = static_cast<uint32_t>(reset_len),
        .num_tokens = num_tokens,
        .latent_dim = latent_dim,
        .k_offset = static_cast<uint32_t>(k_offset),
        .latent_shard = static_cast<uint32_t>(latent_shard),
        .fc1_shared_stride = static_cast<uint32_t>(fc1_shared.stride(0)),
        .shared_col_offset = static_cast<uint32_t>(shared_col_offset),
        .shared_d = static_cast<uint32_t>(shared_d),
        .out_dim = out_dim,
        .sf_rows = sf_rows,
        .eps = static_cast<float>(eps),
        .beta = static_cast<float>(beta),
        .linear_beta = static_cast<float>(linear_beta),
    };
    LaunchKernel(num_tokens, Cfg::kBlockThreads, device.unwrap())
        .enable_pdl(kUsePDL)(moe_rmsnorm_situ_concat_quant_kernel<kUsePDL>, params);
  }
};

}  // namespace sglang::ernie55
