// Fused all-reduce + residual add + RMSNorm (MiniMax M3), 1-shot or 2-shot:
// `residual_out = bf16(allreduce(partial) + residual)`, `out = rmsnorm(residual_out)`.
#include <sgl_kernel/distributed/push/epilogue/residual_rms_norm.cuh>
#include <sgl_kernel/distributed/push/prologue/load.cuh>

#include "launch.cuh"
#include <cstdint>
#if SGLANG_GLM53_TP_C1 == 8
#include <cstdlib>
#endif

namespace sglang::host::distributed::push {
#if SGLANG_GLM53_TP_C1 == 8

// Small draft rows can use the push plane's existing symmetric multicast mapping.
// Keep the same slot, local rank-ordered poll, BF16 rounding and epoch advancement.
inline bool use_nextn_mcast(const CommunicatorRef& comm, const TensorView& residual) {
  if (residual.size(0) != 1 || comm.get()->get_push_obj().mc_workspace == nullptr) return false;
  const char* opt = std::getenv("SGLANG_OPT_NEXTN_H86_MULTICAST");
  return opt && opt[0] == '1' && opt[1] == 0;
}
#endif

// The partial is the `partial` tensor.
template <uint32_t kWorldSize, uint32_t kHiddenSize, uint32_t kClusterSize, bool kUsePDL, bool kTwoShot>
void all_reduce_residual_norm(
    CommunicatorRef comm,
    TensorView out,
    TensorView partial,
    TensorView residual,
    TensorView residual_out,
    TensorView norm_weight,
    float eps) {
  using Launcher = PushLauncher<kWorldSize, kHiddenSize, kClusterSize, kUsePDL, kTwoShot>;
  using Pro = Load;
  using Epi = ResidualRMSNorm<kHiddenSize>;
  CallShape shape;
  const auto pro = Pro::make_params(shape, partial, kHiddenSize);
  const auto epi = Epi::make_params(shape, out, residual, residual_out, norm_weight, eps);
#if SGLANG_GLM53_TP_C1 == 8
  if constexpr (!kTwoShot && (kWorldSize == 8 || kWorldSize == 16) && kHiddenSize == 4096) {
    if (use_nextn_mcast(comm, residual)) {
      Launcher::template launch<ONE_WAVE | MULTICAST, Pro, Epi>(comm, shape, pro, epi);
      return;
    }
  }
#endif
  Launcher::template launch<ONE_WAVE, Pro, Epi>(comm, shape, pro, epi);
}

// The partial is the MoE finalize (+ `shared_output` when given).
template <
    uint32_t kWorldSize,
    uint32_t kHiddenSize,
    uint32_t kClusterSize,
    bool kUsePDL,
    bool kTwoShot,
    uint32_t kTopK,
    typename WeightT>
void moe_finalize_all_reduce_residual_norm(
    CommunicatorRef comm,
    TensorView out,
    TensorView gemm2_out,
    TensorView expanded_idx_to_permuted_idx,
    TensorView expert_weights,
    Optional<TensorView> shared_output,
    TensorView residual,
    TensorView residual_out,
    TensorView norm_weight,
    float eps) {
  using Launcher = PushLauncher<kWorldSize, kHiddenSize, kClusterSize, kUsePDL, kTwoShot>;
  using Epi = ResidualRMSNorm<kHiddenSize>;
  CallShape shape;
  const auto epi = Epi::make_params(shape, out, residual, residual_out, norm_weight, eps);
#if SGLANG_GLM53_TP_C1 == 8
  if constexpr (!kTwoShot && (kWorldSize == 8 || kWorldSize == 16) && kHiddenSize == 4096) {
    if (use_nextn_mcast(comm, residual)) {
      launch_finalize<Launcher, ONE_WAVE | MULTICAST, kHiddenSize, kTopK, WeightT, Epi>(
          comm, shape, gemm2_out, expanded_idx_to_permuted_idx, expert_weights, shared_output, epi);
      return;
    }
  }
#endif
  launch_finalize<Launcher, ONE_WAVE, kHiddenSize, kTopK, WeightT, Epi>(
      comm, shape, gemm2_out, expanded_idx_to_permuted_idx, expert_weights, shared_output, epi);
}

}  // namespace sglang::host::distributed::push
