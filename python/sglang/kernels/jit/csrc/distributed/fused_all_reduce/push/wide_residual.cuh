// Fused all-reduce + Mistral 5 wide-residual write/read + RMSNorm (+ optional MXFP8 quant).
#include <sgl_kernel/distributed/push/epilogue/wide_residual.cuh>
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
    uint32_t kNumStreams,
    bool kHasExtra,
    bool kRead2,
    bool kStoreNormed1,
    bool kQuant1>
void all_reduce_wide_residual(
    CommunicatorRef comm,
    TensorView partial,
    TensorView streams,
    TensorView out_streams,
    Optional<TensorView> extra_update,
    TensorView write_scale,
    TensorView retention,
    TensorView read_weight1,
    TensorView norm_weight1,
    float eps1,
    Optional<TensorView> out1,
    Optional<TensorView> q1,
    Optional<TensorView> sf1,
    Optional<TensorView> read_weight2,
    Optional<TensorView> norm_weight2,
    float eps2,
    Optional<TensorView> out2) {
  using Launcher = PushLauncher<kWorldSize, kHiddenSize, kClusterSize, kUsePDL, kTwoShot>;
  using Pro = Load;
  using Epi = WideResidual<kHiddenSize, kNumStreams, kHasExtra, kRead2, kStoreNormed1, kQuant1>;
  CallShape shape;
  const auto pro = Pro::make_params(shape, partial, kHiddenSize);
  const auto epi = Epi::make_params(
      shape,
      streams,
      out_streams,
      extra_update,
      write_scale,
      retention,
      read_weight1,
      norm_weight1,
      eps1,
      out1,
      q1,
      sf1,
      read_weight2,
      norm_weight2,
      eps2,
      out2);
  if constexpr (kTwoShot) {
    Launcher::template launch<EMPTY_FLAG, Pro, Epi>(comm, shape, pro, epi);
  } else {
    // Allow >1 CTA/SM so larger decode batches (e.g. M=32..64 with c=2..4) do
    // not serialize into multiple 1-CTA/SM waves.
    Launcher::template launch_multicast_if_available<EMPTY_FLAG, Pro, Epi>(comm, shape, pro, epi);
  }
}

}  // namespace sglang::host::distributed::push
