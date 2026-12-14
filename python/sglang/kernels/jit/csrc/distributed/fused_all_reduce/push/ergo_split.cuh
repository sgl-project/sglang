// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// Split-phase 1-shot all-reduce of Ergo's shared-expert partial across MegaMoE (SGLANG_OPT_ERGO_SHARED_AR_SPLIT_PHASE):
// `ergo_shared_partial_push` (1-2 CTAs, beside MegaMoE on a side stream, right after the shared down projection) and,
// after MegaMoE, `ergo_megamoe_out_split_norm_residual_norm` (all SMs: poll + rank-order sum + the MegaMoE boundary
// epilogue `ErgoMoeOutLocalRoutedNormResidualNorm`: the MoE output norm and the post-FFN norm-blend-norm).
#include <sgl_kernel/distributed/push/split.cuh>

#include "ergo_norm.cuh"  // ergo_detail: the boundary's tensor checks and parameters
#include "launch.cuh"
#include <cstdint>

namespace sglang::host::distributed::push {

namespace split_detail {

/// The plane slice the round uses: `num_tokens` rows of `kHiddenSize` bf16 in every slot.
template <uint32_t kWorldSize, uint32_t kHiddenSize>
PushWorkSpace<kWorldSize> workspace(const PushPlaneObj& plane, int64_t num_tokens) {
  const int64_t nbytes = num_tokens * kHiddenSize * static_cast<int64_t>(sizeof(bf16_t));
  CHECK_HOST(num_tokens > 0);
  CHECK_HOST(plane.world_size == kWorldSize) << plane.world_size << " != " << kWorldSize;
  CHECK_HOST(nbytes <= plane.slot_bytes) << nbytes << " > " << plane.slot_bytes;
  return plane.get_workspace<kWorldSize>(nbytes);
}

/// The consumer launch for epilogue `Epi` over `shape`'s rows.
template <
    uint32_t kWorldSize,
    uint32_t kHiddenSize,
    uint32_t kClusterSize,
    bool kUsePDL,
    bool kTriggerEarly,
    Epilogue Epi>
void launch_consume(CommunicatorRef comm, CallShape& shape, const typename Epi::Params& epi) {
  using Tile = RowTile<kHiddenSize, kClusterSize>;
  const auto& plane = comm.get()->get_push_obj();
  const int64_t num_tokens = shape.get_num_tokens();
  const auto params = ConsumeParams<kWorldSize, Epi>{
      .epilogue = epi,
      .ws = workspace<kWorldSize, kHiddenSize>(plane, num_tokens),
      .rank = plane.rank,
  };
  constexpr auto kernel =
      fused_all_reduce_1shot_consume<kWorldSize, kHiddenSize, kClusterSize, kUsePDL, kTriggerEarly, 1, Epi>;
  const auto grid = dim3(static_cast<uint32_t>(num_tokens), kClusterSize);
  LaunchKernel(grid, Tile::kNumThreads, shape.get_device()).enable_pdl(kUsePDL)(kernel, params);
}

}  // namespace split_detail

// Producer: `partial [T, H]` bf16, this rank's shared-expert partial (the down projection without its all-reduce),
// pushed into slot `rank` of every rank's current phase. Multicast when the plane has a multicast VA (one 16-byte
// multimem store per vector), else one unicast store per rank. Launched on the current (side) stream, without PDL;
// kNumCtas 1 or 2 (a 2-CTA cluster: one TPC), kNumThreads 256..1024; the push starts `delay_ns` after the grid.
template <uint32_t kWorldSize, uint32_t kHiddenSize, uint32_t kNumCtas, bool /*kUsePDL*/, uint32_t kNumThreads>
void ergo_shared_partial_push(CommunicatorRef comm, TensorView partial, int64_t delay_ns) {
  static_assert(kNumCtas == 1 || kNumCtas == 2, "one SM or one TPC");
  static_assert(kNumThreads % 32 == 0 && 256 <= kNumThreads && kNumThreads <= 1024);
  constexpr uint32_t kUnroll = 8;
  CallShape shape;
  shape.verify_tensor(partial, kHiddenSize);
  const auto& plane = comm.get()->get_push_obj();
  const int64_t num_tokens = shape.get_num_tokens();
  const auto params = PushOnlyParams<kWorldSize>{
      .partial = get_pointer<const bf16_t>(partial),
      .num_vecs = static_cast<uint32_t>(num_tokens * (kHiddenSize / 8)),
      .ws = split_detail::workspace<kWorldSize, kHiddenSize>(plane, num_tokens),
      .rank = plane.rank,
      .delay_ns = static_cast<uint32_t>(delay_ns),
  };
  const auto launch = [&](auto kernel) {
    auto launcher = LaunchKernel(dim3(kNumCtas), kNumThreads, shape.get_device());
    if constexpr (kNumCtas > 1) launcher.enable_cluster(dim3(kNumCtas, 1, 1));
    launcher(kernel, params);
  };
  if (plane.mc_workspace != nullptr) {
    launch(all_reduce_1shot_push_only<kWorldSize, kNumCtas, kNumThreads, kUnroll, /*kMulticast=*/true>);
  } else {
    launch(all_reduce_1shot_push_only<kWorldSize, kNumCtas, kNumThreads, kUnroll, /*kMulticast=*/false>);
  }
}

// Consumer, the MegaMoE boundary: `allreduce(shared)` from the producer's round, then
// `ErgoMoeOutLocalRoutedNormResidualNorm` with `routed [T, H]` bf16 (MegaMoE's gathered rows, complete on this rank,
// read after the PDL wait), the fp32 residual stream and the boundary's weights; writes `residual_out [T, H]` fp32 and
// `next_input [T, H]` bf16.
template <uint32_t kWorldSize, uint32_t kHiddenSize, uint32_t kClusterSize, bool kUsePDL, bool kTriggerEarly>
void ergo_megamoe_out_split_norm_residual_norm(
    CommunicatorRef comm,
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
  using Epi = ErgoMoeOutLocalRoutedNormResidualNorm<kHiddenSize>;
  CallShape shape;
  shape.verify_tensor(routed, kHiddenSize);
  ergo_detail::verify_f32_weight(shape, shared_norm_weight, kHiddenSize);
  const auto epi = ErgoLocalRoutedParams{
      .b = ergo_detail::make_params<kHiddenSize>(
          shape,
          residual_out,
          next_input,
          residual,
          get_pointer<const float>(shared_norm_weight),
          branch_norm_weight,
          branch_coefficient,
          residual_coefficient,
          next_norm_weight,
          eps),
      .routed = get_pointer<const bf16_t>(routed),
  };
  split_detail::launch_consume<kWorldSize, kHiddenSize, kClusterSize, kUsePDL, kTriggerEarly, Epi>(comm, shape, epi);
}

}  // namespace sglang::host::distributed::push
