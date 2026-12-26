// Fused all-reduce + residual add + RMSNorm + 1x128 UE8M0 FP8 group quantization for Blackwell DeepGEMM,
// 1-shot (unicast or NVLS multicast) or 2-shot:
// `residual_out = bf16(allreduce(partial) + residual)`, `(output_q, output_s) =
// quant_fp8_ue8m0(rmsnorm(residual_out))`.
#include <sgl_kernel/distributed/push/epilogue/residual_rms_norm_fp8_group_quant.cuh>
#include <sgl_kernel/distributed/push/prologue/load.cuh>

#include "launch.cuh"
#include <cstdint>

namespace sglang::host::distributed::push {

template <
    uint32_t kWorldSize,
    uint32_t kHiddenSize,
    uint32_t kClusterSize,
    bool kUsePDL,
    bool kTwoShot,
    bool kPackViaSmem,
    bool kUseMulticast>
void all_reduce_residual_norm_fp8_group_quant_ue8m0(
    CommunicatorRef comm,
    TensorView output_q,
    TensorView output_s,
    TensorView partial,
    TensorView residual,
    TensorView residual_out,
    TensorView norm_weight,
    float eps) {
  using Launcher = PushLauncher<kWorldSize, kHiddenSize, kClusterSize, kUsePDL, kTwoShot>;
  using Pro = Load;
  using Epi = ResidualRMSNormFp8GroupQuant<kHiddenSize, kPackViaSmem>;
  CallShape shape;
  const auto pro = Pro::make_params(shape, partial, kHiddenSize);
  const auto epi = Epi::make_params(shape, output_q, output_s, residual, residual_out, norm_weight, eps);
  if constexpr (!kTwoShot && kUseMulticast) {
    Launcher::template launch_multicast_if_available<ONE_WAVE, Pro, Epi>(comm, shape, pro, epi);
  } else {
    Launcher::template launch<ONE_WAVE, Pro, Epi>(comm, shape, pro, epi);
  }
}

}  // namespace sglang::host::distributed::push
