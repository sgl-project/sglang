// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// Fused all-reduce + Ergo's TP boundary norms (SGLANG_OPT_ERGO_AR_NORM_FUSION): the attention boundary
// (`ergo_norm_residual_norm` of `allreduce(partial)`) and the MoE boundary (`ergo_moe_out_norm_residual_norm` of
// `allreduce(shared)`, `allreduce(routed)`, one AR row per token holding both). The push is multicast when the plane
// has a multicast VA. The AR sum is the unfused all-reduce's (rank order, rounded to bf16).
#include <sgl_kernel/distributed/push/epilogue/ergo_norm.cuh>
#include <sgl_kernel/distributed/push/prologue/load.cuh>

#include "launch.cuh"
#include <cstdint>

namespace sglang::host::distributed::push {

namespace ergo_detail {

inline void verify_f32_rows(CallShape& shape, TensorView t, int64_t hidden_size) {
  TensorMatcher({shape.m_tokens, hidden_size})  //
      .with_dtype<float>()
      .with_device(shape.m_device)
      .ensure_alignment(16)
      .verify(t);
}

inline void verify_f32_weight(CallShape& shape, TensorView t, int64_t hidden_size) {
  TensorMatcher({hidden_size})  //
      .with_dtype<float>()
      .with_device(shape.m_device)
      .ensure_alignment(16)
      .verify(t);
}

template <uint32_t kHiddenSize>
ErgoBoundaryParams make_params(
    CallShape& shape,
    TensorView residual_out,
    TensorView next_input,
    TensorView residual,
    const float* shared_norm_weight,
    TensorView branch_norm_weight,
    TensorView branch_coefficient,
    TensorView residual_coefficient,
    TensorView next_norm_weight,
    float eps) {
  verify_f32_rows(shape, residual_out, kHiddenSize);
  verify_f32_rows(shape, residual, kHiddenSize);
  shape.verify_tensor(next_input, kHiddenSize);
  for (auto w : {branch_norm_weight, branch_coefficient, residual_coefficient, next_norm_weight}) {
    verify_f32_weight(shape, w, kHiddenSize);
  }
  return {
      .residual_out = get_pointer<float>(residual_out),
      .next_input = get_pointer<bf16_t>(next_input),
      .residual = get_pointer<const float>(residual),
      .shared_norm_weight = shared_norm_weight,
      .branch_norm_weight = get_pointer<const float>(branch_norm_weight),
      .branch_coefficient = get_pointer<const float>(branch_coefficient),
      .residual_coefficient = get_pointer<const float>(residual_coefficient),
      .next_norm_weight = get_pointer<const float>(next_norm_weight),
      .eps = eps,
  };
}

}  // namespace ergo_detail

// Attention boundary: `partial [T, H]` bf16 is this rank's o_proj output. kTriggerAfterPush
// (SGLANG_OPT_ERGO_AR_NORM_TRIGGER_AFTER_PUSH): the PDL trigger right after the push instead of after the epilogue.
// kTwoShot (SGLANG_OPT_ERGO_AR_NORM_TWO_SHOT_MIN_ROWS_ATTN): the unicast 2-shot push (`fused_all_reduce_2shot`; the
// PDL trigger after the epilogue, or with kTriggerAfterPush, here SGLANG_OPT_ERGO_AR_NORM_TWO_SHOT_TRIGGER_AFTER_PUSH,
// after its first push).
template <
    uint32_t kWorldSize,
    uint32_t kHiddenSize,
    uint32_t kClusterSize,
    bool kUsePDL,
    bool kTriggerAfterPush,
    bool kTwoShot = false>
void all_reduce_ergo_norm_residual_norm(
    CommunicatorRef comm,
    TensorView partial,
    TensorView residual,
    TensorView branch_norm_weight,
    TensorView branch_coefficient,
    TensorView residual_coefficient,
    TensorView next_norm_weight,
    TensorView residual_out,
    TensorView next_input,
    float eps) {
  using Pro = Load;
  using Epi = ErgoNormResidualNorm<kHiddenSize>;
  CallShape shape;
  const auto pro = Pro::make_params(shape, partial, kHiddenSize);
  const auto epi = ergo_detail::make_params<kHiddenSize>(
      shape,
      residual_out,
      next_input,
      residual,
      nullptr,
      branch_norm_weight,
      branch_coefficient,
      residual_coefficient,
      next_norm_weight,
      eps);
  constexpr uint32_t kTrigger = kTriggerAfterPush ? TRIGGER_AFTER_PUSH : EMPTY_FLAG;
  if constexpr (kTwoShot) {
    using Launcher = PushLauncher<kWorldSize, kHiddenSize, kClusterSize, kUsePDL, /*kTwoShot=*/true>;
    Launcher::template launch<kTrigger, Pro, Epi>(comm, shape, pro, epi);
  } else {
    using Launcher = PushLauncher<kWorldSize, kHiddenSize, kClusterSize, kUsePDL, /*kTwoShot=*/false>;
    Launcher::template launch_multicast_if_available<ONE_WAVE | kTrigger, Pro, Epi>(comm, shape, pro, epi);
  }
}

// MoE boundary: `shared [T, H]` and `routed [T, H]` bf16 are this rank's shared-expert and routed-expert partials;
// the AR row is `2 * H` wide (`ErgoPackLayout`), so the launch runs at hidden `2 * H` (1-shot). kTriggerAfterPush as in
// the attention boundary.
template <uint32_t kWorldSize, uint32_t kHiddenSize, uint32_t kClusterSize, bool kUsePDL, bool kTriggerAfterPush>
void ergo_moe_out_all_reduce_norm_residual_norm(
    CommunicatorRef comm,
    TensorView shared,
    TensorView routed,
    TensorView residual,
    TensorView shared_norm_weight,
    TensorView branch_norm_weight,
    TensorView branch_coefficient,
    TensorView residual_coefficient,
    TensorView next_norm_weight,
    TensorView residual_out,
    TensorView next_input,
    float eps) {
  using Launcher = PushLauncher<kWorldSize, 2 * kHiddenSize, kClusterSize, kUsePDL, /*kTwoShot=*/false>;
  using Pro = ErgoPackLoad<kHiddenSize, kClusterSize>;
  using Epi = ErgoMoeOutNormResidualNorm<kHiddenSize, kClusterSize>;
  CallShape shape;
  const auto pro = Pro::make_params(shape, shared, routed);
  ergo_detail::verify_f32_weight(shape, shared_norm_weight, kHiddenSize);
  const auto epi = ergo_detail::make_params<kHiddenSize>(
      shape,
      residual_out,
      next_input,
      residual,
      get_pointer<const float>(shared_norm_weight),
      branch_norm_weight,
      branch_coefficient,
      residual_coefficient,
      next_norm_weight,
      eps);
  constexpr uint32_t kFlags = ONE_WAVE | (kTriggerAfterPush ? TRIGGER_AFTER_PUSH : EMPTY_FLAG);
  Launcher::template launch_multicast_if_available<kFlags, Pro, Epi>(comm, shape, pro, epi);
}

// MoE boundary with the persistent experts' weighted sum in its prologue (SGLANG_OPT_ERGO_PE_RAW_TAIL): as
// `ergo_moe_out_all_reduce_norm_residual_norm`, the routed partial formed from the raw-tail launch's `y [64 * 8 * H]`
// bf16, `ssq [64 * 8 * 64]` fp32, `gain [win, H]` fp32 and `meta [8 * 8 * 4]` int32 (`ErgoPeRawPackLoad`).
template <uint32_t kWorldSize, uint32_t kHiddenSize, uint32_t kClusterSize, bool kUsePDL, bool kTriggerAfterPush>
void ergo_pe_raw_moe_out_all_reduce_norm_residual_norm(
    CommunicatorRef comm,
    TensorView shared,
    TensorView y,
    TensorView ssq,
    TensorView gain,
    TensorView meta,
    double pe_eps,
    TensorView residual,
    TensorView shared_norm_weight,
    TensorView branch_norm_weight,
    TensorView branch_coefficient,
    TensorView residual_coefficient,
    TensorView next_norm_weight,
    TensorView residual_out,
    TensorView next_input,
    float eps) {
  using Launcher = PushLauncher<kWorldSize, 2 * kHiddenSize, kClusterSize, kUsePDL, /*kTwoShot=*/false>;
  using Pro = ErgoPeRawPackLoad<kHiddenSize, kClusterSize>;
  using Epi = ErgoMoeOutNormResidualNorm<kHiddenSize, kClusterSize>;
  constexpr uint32_t kFlags = ONE_WAVE | (kTriggerAfterPush ? TRIGGER_AFTER_PUSH : EMPTY_FLAG);
  CallShape shape;
  const auto pro = Pro::make_params(shape, shared, y, ssq, gain, meta, static_cast<float>(pe_eps));
  TensorMatcher({64 * 8 * static_cast<int64_t>(kHiddenSize)})
      .with_dtype<bf16_t>()
      .with_device(shape.m_device)
      .ensure_alignment(16)
      .verify(y);
  TensorMatcher({64 * 8 * 64}).with_dtype<float>().with_device(shape.m_device).ensure_alignment(16).verify(ssq);
  TensorMatcher({-1, static_cast<int64_t>(kHiddenSize)})
      .with_dtype<float>()
      .with_device(shape.m_device)
      .ensure_alignment(16)
      .verify(gain);
  TensorMatcher({8 * 8 * 4}).with_dtype<int32_t>().with_device(shape.m_device).ensure_alignment(16).verify(meta);
  RuntimeCheck(shape.get_num_tokens() <= 8, "ergo_pe_raw: at most 8 rows");
  ergo_detail::verify_f32_weight(shape, shared_norm_weight, kHiddenSize);
  const auto epi = ergo_detail::make_params<kHiddenSize>(
      shape,
      residual_out,
      next_input,
      residual,
      get_pointer<const float>(shared_norm_weight),
      branch_norm_weight,
      branch_coefficient,
      residual_coefficient,
      next_norm_weight,
      eps);
  Launcher::template launch_multicast_if_available<kFlags, Pro, Epi>(comm, shape, pro, epi);
}

}  // namespace sglang::host::distributed::push
