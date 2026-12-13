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

// Attention boundary: `partial [T, H]` bf16 is this rank's o_proj output. kTwoShot (SGLANG_OPT_ERGO_AR_NORM_TWO_SHOT_
// MIN_ROWS_ATTN): the unicast 2-shot push (`fused_all_reduce_2shot`; the PDL trigger after the epilogue).
template <uint32_t kWorldSize, uint32_t kHiddenSize, uint32_t kClusterSize, bool kUsePDL, bool kTwoShot = false>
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
  if constexpr (kTwoShot) {
    using Launcher = PushLauncher<kWorldSize, kHiddenSize, kClusterSize, kUsePDL, /*kTwoShot=*/true>;
    Launcher::template launch<EMPTY_FLAG, Pro, Epi>(comm, shape, pro, epi);
  } else {
    using Launcher = PushLauncher<kWorldSize, kHiddenSize, kClusterSize, kUsePDL, /*kTwoShot=*/false>;
    Launcher::template launch_multicast_if_available<ONE_WAVE, Pro, Epi>(comm, shape, pro, epi);
  }
}

// MoE boundary: `shared [T, H]` and `routed [T, H]` bf16 are this rank's shared-expert and routed-expert partials;
// the AR row is `2 * H` wide (`ErgoPackLayout`), so the launch runs at hidden `2 * H` (1-shot).
template <uint32_t kWorldSize, uint32_t kHiddenSize, uint32_t kClusterSize, bool kUsePDL>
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
  Launcher::template launch_multicast_if_available<ONE_WAVE, Pro, Epi>(comm, shape, pro, epi);
}

}  // namespace sglang::host::distributed::push
