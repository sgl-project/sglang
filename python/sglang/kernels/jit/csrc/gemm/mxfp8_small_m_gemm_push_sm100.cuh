#pragma once

#include <sgl_kernel/vec.cuh>

#include <sgl_kernel/distributed/communicator.cuh>
#include <sgl_kernel/distributed/push/port.cuh>

#include "mxfp8_small_m_gemm_sm100.cuh"

namespace sglang {

namespace device::mxfp8_small_m_gemm_push {

namespace base = device::mxfp8_small_m_gemm;

template <uint32_t kWorldSize>
struct Params : base::BaseParams {
  device::distributed::PushWorkSpace<kWorldSize> ws;
  uint32_t rank;
};

template <
    uint32_t kTok,
    uint32_t kStages,
    uint32_t kSplitK,
    bool kUsePDL,
    uint32_t kWorldSize,
    bool kMulticast,
    uint32_t kMinBlocks,
    bool kTwoShot = false>
__global__ void __launch_bounds__(base::kThreads, kMinBlocks) mxfp8_small_m_gemm_push_kernel(
    const __grid_constant__ CUtensorMap w_map,
    const __grid_constant__ CUtensorMap x_map,
    const __grid_constant__ Params<kWorldSize> p) {
  constexpr uint32_t kOutStage = (kSplitK > 1) ? ((kTok == 64u) ? 2u : 1u) : 0u;
  static_assert(kStages > kOutStage, "kStages must leave a non-overlapping smem.w slot for s_out");
  base::run_mainloop<kTok, kStages, kSplitK, kUsePDL, /*kCheckNBounds=*/false>(
      &w_map,
      &x_map,
      p,
      [&](base::Smem<kTok, kStages>& smem, const float (&acc)[kTok], uint32_t row_in_tile, uint32_t w_tile, uint32_t) {
        auto* s_out = reinterpret_cast<bf16_t(*)[base::kWRows]>(smem.w[kOutStage]);
#pragma unroll
        for (uint32_t j = 0; j < kTok; ++j) {
          if (j < p.num_tokens) {
            s_out[j][row_in_tile] = cast<bf16_t, fp32_t>(acc[j]);
          }
        }
        // Named barrier 1 syncs only the 4 epilogue warps without stalling TMA/MMA warps.
        asm volatile("bar.sync 1, 128;" ::: "memory");
        const auto epoch = device::distributed::PushEpoch<kWorldSize>{p.ws};
        const uint32_t row_vecs = p.num_out / 8u;
        const uint32_t tile_vec_base = w_tile * 16u;
        const uint32_t total_vecs = p.num_tokens * 16u;
        for (uint32_t idx = row_in_tile; idx < total_vecs; idx += 128u) {
          const uint32_t m_idx = idx >> 4;
          const uint32_t v_in_tile = idx & 15u;
          const uint32_t vid = m_idx * row_vecs + tile_vec_base + v_in_tile;
          device::distributed::VecStorage<bf16_t> vec;
          *reinterpret_cast<uint4*>(&vec) = *reinterpret_cast<const uint4*>(&s_out[m_idx][v_in_tile * 8u]);
          if constexpr (kTwoShot) {
            const uint32_t owner = m_idx % kWorldSize;
            const auto port = device::distributed::push::PushPort<bf16_t, kWorldSize>{
                p.ws.workspaces.data(), epoch.slot_offset(p.rank)};
            port.store(owner, vid, vec);
          } else if constexpr (kMulticast) {
            const auto port =
                device::distributed::push::MulticastPushPort<bf16_t>{p.ws.mc_workspace, epoch.slot_offset(p.rank)};
            port.store(vid, vec);
          } else {
            const auto port = device::distributed::push::PushPort<bf16_t, kWorldSize>{
                p.ws.workspaces.data(), epoch.slot_offset(p.rank)};
            port.store(vid, vec);
          }
        }
      });
}

}  // namespace device::mxfp8_small_m_gemm_push

template <
    uint32_t kTok,
    uint32_t kStages,
    uint32_t kSplitK,
    bool kUsePDL,
    uint32_t kWorldSize,
    uint32_t kMinBlocks = 1,
    bool kTwoShot = false>
void mxfp8_small_m_gemm_push(
    host::distributed::CommunicatorRef ref,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView x_scale,
    tvm::ffi::TensorView w,
    tvm::ffi::TensorView w_scale) {
  using namespace host;
  namespace base = device::mxfp8_small_m_gemm;
  using device::mxfp8_small_m_gemm_push::mxfp8_small_m_gemm_push_kernel;
  using device::mxfp8_small_m_gemm_push::Params;

  auto M = SymbolicSize{"num_tokens"};
  auto N = SymbolicSize{"num_out"};
  auto K = SymbolicSize{"k"};
  auto ld_out = SymbolicSize{"out_stride"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();

  TensorMatcher({M, K}).with_dtype<fp8_e4m3_t>().with_device(device).ensure_alignment(16).verify(x);
  TensorMatcher({N, K}).with_dtype<fp8_e4m3_t>().with_device(device).ensure_alignment(16).verify(w);
  TensorMatcher({M, N}).with_strides({ld_out, 1}).with_dtype<bf16_t>().with_device(device).verify(out);
  TensorMatcher({-1}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(x_scale);
  TensorMatcher({-1}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(w_scale);

  const int64_t m = M.unwrap(), n = N.unwrap(), k = K.unwrap();
  CHECK_HOST(m >= 1 && m <= kTok && n >= base::kWRows && n % base::kWRows == 0 && k % base::kBlock == 0);
  CHECK_HOST(ld_out.unwrap() == n);
  const auto& push = ref.get()->get_push_obj();
  CHECK_HOST(push.world_size == kWorldSize) << "communicator holds " << push.world_size << " ranks";
  const int64_t nbytes = m * n * static_cast<int64_t>(sizeof(bf16_t));
  CHECK_HOST(nbytes <= push.slot_bytes) << nbytes << " bytes exceed the push slot";

  const uint32_t num_k_tiles = static_cast<uint32_t>(k / base::kBlock);
  const uint32_t num_n_tiles = static_cast<uint32_t>(n / base::kWRows);
  CHECK_HOST(static_cast<int64_t>(w_scale.size(0)) >= int64_t(num_n_tiles) * num_k_tiles * base::kAtomBytes);
  CHECK_HOST(static_cast<int64_t>(x_scale.size(0)) >= int64_t(num_k_tiles) * base::kAtomBytes);
  const DLDevice dev = device.unwrap();

  const auto maps = base::make_tma_maps<kTok>(w.data_ptr(), x.data_ptr(), m, n, k);
  const auto ws = push.get_workspace<kWorldSize>(nbytes);
  const Params<kWorldSize> params{
      base::BaseParams{
          static_cast<const uint8_t*>(w_scale.data_ptr()),
          static_cast<const uint8_t*>(x_scale.data_ptr()),
          static_cast<uint32_t>(m),
          static_cast<uint32_t>(n),
          num_k_tiles,
      },
      ws,
      push.rank,
  };

  if constexpr (!kTwoShot) {
    if (ws.mc_workspace != nullptr) {
      base::launch_kernel<
          kTok,
          kStages,
          kSplitK,
          kUsePDL,
          mxfp8_small_m_gemm_push_kernel<kTok, kStages, kSplitK, kUsePDL, kWorldSize, true, kMinBlocks, false>>(
          dev, num_n_tiles, maps.w_map, maps.x_map, params);
      return;
    }
  }
  base::launch_kernel<
      kTok,
      kStages,
      kSplitK,
      kUsePDL,
      mxfp8_small_m_gemm_push_kernel<kTok, kStages, kSplitK, kUsePDL, kWorldSize, false, kMinBlocks, kTwoShot>>(
      dev, num_n_tiles, maps.w_map, maps.x_map, params);
}

}  // namespace sglang
