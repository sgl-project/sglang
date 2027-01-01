#include <sgl_kernel/distributed/pull/epilogue/residual_rms_norm.cuh>

#include "launch.cuh"
#include <algorithm>
#include <cstdint>

namespace sglang::host::distributed::pull {

template <uint32_t kHiddenSize, bool kUsePDL>
void all_reduce_residual_norm(
    CommunicatorRef comm,
    TensorView partial,
    int64_t partial_mc,
    TensorView residual,
    TensorView norm_weight,
    float eps,
    int64_t num_blocks) {
  using Epi = ResidualRMSNorm<kHiddenSize>;
  CallShape shape;
  shape.verify_tensor(partial, kHiddenSize);
  shape.verify_weight(norm_weight, kHiddenSize);

  // The residual is gathered in equal-sized chunks. Padding on the last shard must never enter the multicast.
  const auto& plane = comm.get()->get_pull_obj();
  const int64_t tokens = shape.get_num_tokens();
  const int64_t width = (tokens + plane.world_size - 1) / plane.world_size;
  const int64_t row0 = std::min(tokens, plane.rank * width);
  const int64_t rows = std::min(width, tokens - row0);
  TensorMatcher({width, kHiddenSize})
      .with_dtype<bf16_t>()
      .with_device(shape.m_device)
      .ensure_alignment(16)
      .verify(residual);

  const auto epi = typename Epi::Params{
      .residual = get_pointer<bf16_t>(residual),
      .norm_weight = get_pointer<const bf16_t>(norm_weight),
      .out_mc = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(partial_mc)),
      .eps = eps,
  };
  PullLauncher<kUsePDL, 1>::template launch<Epi>(comm, shape, epi, partial_mc, row0, rows, num_blocks, 1);
}

}  // namespace sglang::host::distributed::pull
