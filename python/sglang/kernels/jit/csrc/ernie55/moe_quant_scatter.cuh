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

#include <cstdint>

namespace sglang::ernie55 {

struct MoeQuantScatterConfig {
  static constexpr uint32_t kGroupSize = 32u;
  static constexpr uint32_t kVecElems = 8u;
  static constexpr uint32_t kThreadsPerGroup = kGroupSize / kVecElems;
};

struct MoeQuantScatterParams {
  const bf16_t* __restrict__ x;
  fp8_e4m3_t* __restrict__ out;
  uint8_t* __restrict__ out_scale;
  const int32_t* __restrict__ src2dst;
  const int32_t* __restrict__ topk_ids;
  uint32_t x_stride;
  uint32_t hidden;
  uint32_t num_groups;
  uint32_t m_max;
  uint32_t per_expert_sf;
};

template <uint32_t kTopK, bool kUsePDL, bool kEarlyPDL>
__global__ __launch_bounds__(1024, 2) void moe_quant_scatter_kernel(
    const MoeQuantScatterParams __grid_constant__ params) {
  using namespace device;
  using Cfg = MoeQuantScatterConfig;
  using deepseek_v4::fp8::cast_to_ue8m0;
  using deepseek_v4::fp8::pack_fp8;

  using InputVec = AlignedVector<bf16x2_t, Cfg::kVecElems / 2>;
  using OutputVec = AlignedVector<fp8x2_e4m3_t, Cfg::kVecElems / 2>;
  static_assert(kTopK <= kWarpThreads, "kTopK must fit in a warp");

  const uint32_t token_id = blockIdx.x;
  const uint32_t tid = threadIdx.x;

  if constexpr (kEarlyPDL) {
    PDLTriggerSecondary<kUsePDL>();
  }
  PDLWaitPrimary<kUsePDL>();

  const auto* token_in = params.x + static_cast<uint64_t>(token_id) * params.x_stride;
  InputVec in_vec;
  in_vec.load(token_in, tid);

  float local_max = 0.0f;
  float vals[Cfg::kVecElems];
#pragma unroll
  for (uint32_t i = 0; i < Cfg::kVecElems / 2; ++i) {
    const auto [v0, v1] = cast<fp32x2_t>(in_vec[i]);
    vals[2 * i + 0] = v0;
    vals[2 * i + 1] = v1;
    local_max = fmaxf(local_max, fmaxf(fabsf(v0), fabsf(v1)));
  }
  local_max = warp::reduce_max<Cfg::kThreadsPerGroup>(local_max);
  const float absmax = fmaxf(local_max, 1e-10f);
  const uint32_t ue8m0_exp = cast_to_ue8m0(absmax / math::FP8_E4M3_MAX);
  const float inv_scale = __uint_as_float((254u - ue8m0_exp) << 23);

  OutputVec out_vec;
#pragma unroll
  for (uint32_t i = 0; i < Cfg::kVecElems / 2; ++i) {
    out_vec[i] = pack_fp8(vals[2 * i + 0] * inv_scale, vals[2 * i + 1] * inv_scale);
  }

  const auto* src2dst_row = params.src2dst + static_cast<uint64_t>(token_id) * kTopK;
  const auto* topk_ids_row = params.topk_ids + static_cast<uint64_t>(token_id) * kTopK;
  int32_t dst_rows[kTopK];
#pragma unroll
  for (uint32_t i = 0; i < kTopK; ++i) {
    dst_rows[i] = (topk_ids_row[i] >= 0) ? src2dst_row[i] : -1;
  }

  if constexpr (!kEarlyPDL) {
    PDLTriggerSecondary<kUsePDL>();
  }

#pragma unroll
  for (uint32_t i = 0; i < kTopK; ++i) {
    const int32_t dst = dst_rows[i];
    if (dst < 0) continue;
    out_vec.store(params.out + static_cast<uint64_t>(dst) * params.hidden, tid);
  }

  const uint32_t group_id = tid / Cfg::kThreadsPerGroup;
  const uint32_t within_group = tid % Cfg::kThreadsPerGroup;
  const uint32_t num_k_tiles = params.num_groups / 4u;
#pragma unroll
  for (uint32_t i = within_group; i < kTopK; i += Cfg::kThreadsPerGroup) {
    const int32_t dst = dst_rows[i];
    if (dst < 0) continue;
    const uint32_t row = static_cast<uint32_t>(dst);
    const uint32_t sf_row = params.per_expert_sf ? (row / params.m_max) * 128u + (row % params.m_max) : row;
    const uint32_t n_local = sf_row % 128u;
    const uint32_t cutlass_byte = ((sf_row / 128u) * num_k_tiles + group_id / 4u) * 512u + (n_local % 32u) * 16u +
                                  (n_local / 32u) * 4u + (group_id % 4u);
    params.out_scale[cutlass_byte] = static_cast<uint8_t>(ue8m0_exp);
  }
}

template <int64_t kTopK, bool kUsePDL, bool kEarlyPDL>
struct MoeQuantScatterKernel {
  static void run(
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView out,
      tvm::ffi::TensorView out_scale,
      tvm::ffi::TensorView src2dst,
      tvm::ffi::TensorView topk_ids,
      int64_t topk) {
    using namespace host;
    auto device = SymbolicDevice{};
    auto M = SymbolicSize{"num_tokens"};
    auto XS = SymbolicSize{"x_cols"};
    auto H = SymbolicSize{"hidden"};
    auto E = SymbolicSize{"num_experts"};
    auto MM = SymbolicSize{"m_max"};
    auto SFR = SymbolicSize{"sf_rows"};
    auto NG = SymbolicSize{"num_groups"};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, XS}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({E, MM, H}).with_dtype<fp8_e4m3_t>().with_device(device).verify(out);
    TensorMatcher({SFR, NG}).with_dtype<uint8_t>().with_device(device).verify(out_scale);

    const uint32_t num_tokens = static_cast<uint32_t>(M.unwrap());
    const uint32_t x_cols = static_cast<uint32_t>(XS.unwrap());
    const uint32_t hidden = static_cast<uint32_t>(H.unwrap());
    const uint32_t m_max = static_cast<uint32_t>(MM.unwrap());
    const uint32_t num_experts = static_cast<uint32_t>(E.unwrap());
    const uint32_t sf_rows = static_cast<uint32_t>(SFR.unwrap());
    RuntimeCheck(x_cols >= hidden, "x_cols must be >= hidden");
    RuntimeCheck(hidden % 32 == 0, "hidden must be divisible by 32");
    const uint32_t threads = hidden / 8u;
    RuntimeCheck(threads > 0 && threads <= 1024, "hidden/8 must be in (0, 1024]");
    RuntimeCheck(topk == kTopK, "topk does not match compiled template");
    const uint32_t per_expert_sf = (sf_rows == num_experts * 128u) ? 1u : 0u;
    RuntimeCheck(
        per_expert_sf || sf_rows == num_experts * m_max,
        "out_scale rows must be E*128 (per-expert) or E*m_max (flat)");
    if (num_tokens == 0) return;

    const auto params = MoeQuantScatterParams{
        .x = static_cast<const bf16_t*>(x.data_ptr()),
        .out = static_cast<fp8_e4m3_t*>(out.data_ptr()),
        .out_scale = static_cast<uint8_t*>(out_scale.data_ptr()),
        .src2dst = static_cast<const int32_t*>(src2dst.data_ptr()),
        .topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
        .x_stride = static_cast<uint32_t>(x.stride(0)),
        .hidden = hidden,
        .num_groups = hidden / 32u,
        .m_max = m_max,
        .per_expert_sf = per_expert_sf,
    };
    LaunchKernel(num_tokens, threads, device.unwrap())
        .enable_pdl(kUsePDL)(
            moe_quant_scatter_kernel<static_cast<uint32_t>(kTopK), kUsePDL, kEarlyPDL>,
            params);
  }
};

}  // namespace sglang::ernie55
