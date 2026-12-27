// Fused all-reduce + residual add + RMSNorm (MiniMax M3, GLM-5), 1-shot or 2-shot:
// `residual_out = bf16(allreduce(partial) + residual)`, `out = rmsnorm(residual_out)`; with `kFp8G128`, also `out`'s
// 1x128 FP8 quant in DeepGEMM's packed UE8M0 activation layout.
#include <sgl_kernel/distributed/push/epilogue/residual_rms_norm.cuh>
#include <sgl_kernel/distributed/push/prologue/load.cuh>

#include "launch.cuh"
#include <cstdint>

namespace sglang::host::distributed::push {

// The partial is the `partial` tensor.
template <
    uint32_t kWorldSize,
    uint32_t kHiddenSize,
    uint32_t kClusterSize,
    bool kUsePDL,
    bool kTwoShot,
    bool kFp8G128,
    bool kMxfp8G32 = false>
void all_reduce_residual_norm(
    CommunicatorRef comm,
    TensorView out,
    TensorView partial,
    TensorView residual,
    TensorView residual_out,
    TensorView norm_weight,
    float eps,
    Optional<TensorView> quantized,
    Optional<TensorView> scales) {
  using Launcher = PushLauncher<kWorldSize, kHiddenSize, kClusterSize, kUsePDL, kTwoShot>;
  using Pro = Load;
  using Epi = ResidualRMSNorm<kHiddenSize, kFp8G128, kMxfp8G32>;
  CallShape shape;
  const auto pro = Pro::make_params(shape, partial, kHiddenSize);
  const auto epi = Epi::make_params(shape, out, residual, residual_out, norm_weight, eps, quantized, scales);
  if constexpr (!kTwoShot) {
    if (shape.get_num_tokens() * kClusterSize <= 96) {
      Launcher::template launch_multicast_if_available<ONE_WAVE | TRIGGER_AFTER_PUSH, Pro, Epi>(comm, shape, pro, epi);
      return;
    }
    Launcher::template launch_multicast_if_available<ONE_WAVE, Pro, Epi>(comm, shape, pro, epi);
    return;
  }
  Launcher::template launch<ONE_WAVE, Pro, Epi>(comm, shape, pro, epi);
}

// The partial is already in this epoch's slots (producer-pushed, 1-shot or 2-shot); `out` only gives the shape.
template <
    uint32_t kWorldSize,
    uint32_t kHiddenSize,
    uint32_t kClusterSize,
    bool kUsePDL,
    bool kFp8G128,
    bool kMxfp8G32 = false,
    bool kTwoShot = false>
void all_reduce_residual_norm_prepushed(
    CommunicatorRef comm,
    TensorView out,
    TensorView residual,
    TensorView residual_out,
    TensorView norm_weight,
    float eps,
    Optional<TensorView> quantized,
    Optional<TensorView> scales) {
  using Launcher = PushLauncher<kWorldSize, kHiddenSize, kClusterSize, kUsePDL, kTwoShot>;
  using Pro = Load;
  using Epi = ResidualRMSNorm<kHiddenSize, kFp8G128, kMxfp8G32>;
  CallShape shape;
  const auto pro = Pro::make_params(shape, out, kHiddenSize);
  const auto epi = Epi::make_params(shape, out, residual, residual_out, norm_weight, eps, quantized, scales);
  if constexpr (kTwoShot) {
    Launcher::template launch<ONE_WAVE | PRE_PUSHED | PREFETCH_METADATA, Pro, Epi>(comm, shape, pro, epi);
  } else if (shape.get_num_tokens() * kClusterSize <= 96) {
    Launcher::template launch<ONE_WAVE | PRE_PUSHED | TRIGGER_AFTER_PUSH | PREFETCH_METADATA, Pro, Epi>(
        comm, shape, pro, epi);
  } else {
    Launcher::template launch<ONE_WAVE | PRE_PUSHED | PREFETCH_METADATA, Pro, Epi>(comm, shape, pro, epi);
  }
}

// The partial is the MoE finalize (+ `shared_output` when given).
template <
    uint32_t kWorldSize,
    uint32_t kHiddenSize,
    uint32_t kClusterSize,
    bool kUsePDL,
    bool kTwoShot,
    uint32_t kTopK,
    typename WeightT,
    bool kFp8G128,
    bool kMxfp8G32 = false>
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
    float eps,
    Optional<TensorView> quantized,
    Optional<TensorView> scales,
    bool prefetch_metadata = false) {
  using Launcher = PushLauncher<kWorldSize, kHiddenSize, kClusterSize, kUsePDL, kTwoShot>;
  using Epi = ResidualRMSNorm<kHiddenSize, kFp8G128, kMxfp8G32>;
  CallShape shape;
  const auto epi = Epi::make_params(shape, out, residual, residual_out, norm_weight, eps, quantized, scales);
  if constexpr (!kTwoShot) {
    if (shape.get_num_tokens() * kClusterSize <= 96) {
      launch_finalize<Launcher, ONE_WAVE | TRIGGER_AFTER_PUSH, kHiddenSize, kTopK, WeightT, Epi>(
          comm, shape, gemm2_out, expanded_idx_to_permuted_idx, expert_weights, shared_output, epi, prefetch_metadata);
      return;
    }
  }
  launch_finalize<Launcher, ONE_WAVE, kHiddenSize, kTopK, WeightT, Epi>(
      comm, shape, gemm2_out, expanded_idx_to_permuted_idx, expert_weights, shared_output, epi, prefetch_metadata);
}

}  // namespace sglang::host::distributed::push
