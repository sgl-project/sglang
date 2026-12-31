#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/distributed/communicator.cuh>
#include <sgl_kernel/distributed/push/port.cuh>
#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>
#include <sgl_kernel/ptx/tcgen05.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <atomic>
#include <cuda.h>

namespace sglang {

namespace device::mxfp8_small_m_gemm_push {

using tcgen05 = ptx::TCGen05<1>;
using Desc = ptx::TCGen05Common;

inline constexpr uint32_t kWRows = 128;
inline constexpr uint32_t kBlock = 128;
inline constexpr uint32_t kAtomBytes = 512;
inline constexpr uint32_t kThreads = 192;
enum Warp : uint32_t { WARP_TMA = 4, WARP_MMA = 5 };

struct BaseParams {
  const uint8_t* __restrict__ w_sf;
  const uint8_t* __restrict__ x_sf;
  uint32_t num_tokens;
  uint32_t num_out;
  uint32_t num_k_tiles;
};

template <uint32_t kWorldSize>
struct Params : BaseParams {
  device::distributed::PushWorkSpace<kWorldSize> ws;
  uint32_t rank;
};

template <uint32_t N>
struct Ring {
  uint32_t stage = 0, phase = 0;
  SGL_DEVICE void advance() {
    if (++stage == N) {
      stage = 0;
      phase ^= 1;
    }
  }
};

SGL_DEVICE uint32_t mapa_shared(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}

SGL_DEVICE float4 ld_shared_cluster_v4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "r"(addr)
               : "memory");
  return v;
}

SGL_DEVICE void barrier_cluster_arrive_release() {
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
}

SGL_DEVICE void barrier_cluster_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}

SGL_DEVICE void barrier_cluster_wait_acquire() {
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

SGL_DEVICE void tma_load_2d_evict_first(uint32_t dst, const CUtensorMap* tmap, int32_t c0, int32_t c1, uint64_t* bar) {
  constexpr uint64_t kEvictFirst = 0x12F0000000000000ULL;
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, "
      "%3}], [%4], %5;" ::"r"(dst),
      "l"(tmap),
      "r"(c0),
      "r"(c1),
      "r"(ptx::to_shared(bar)),
      "l"(kEvictFirst)
      : "memory");
}

template <uint32_t kTok, uint32_t kStages>
struct Smem {
  alignas(1024) uint8_t w[kStages][kWRows * kBlock];
  alignas(1024) uint8_t x[kStages][kTok * kBlock];
  alignas(128) uint8_t sfa[kStages][kAtomBytes];
  alignas(128) uint8_t sfb[kStages][kAtomBytes];
  alignas(8) uint64_t full[kStages];
  uint64_t empty[kStages];
  uint64_t tmem_done;
  uint32_t tmem_base;
};

template <uint32_t kTok, uint32_t kStages, uint32_t kSplitK, bool kUsePDL, typename Epilogue>
SGL_DEVICE void
run_mainloop(const CUtensorMap* w_map, const CUtensorMap* x_map, const BaseParams& p, Epilogue&& epilogue) {
  static_assert(kTok == 8 || kTok == 16 || kTok == 32 || kTok == 64);
  static_assert(kStages >= 2 && kSplitK >= 1);
  static_assert(kSplitK == 1 || kStages * kWRows * kBlock >= kWRows * kTok * sizeof(float));
  using S = Smem<kTok, kStages>;
  constexpr uint32_t kSfBase = kTok > 16u ? kTok : 16u;
  constexpr uint32_t kTmemCols = get_tmem_cols(kSfBase + 8 * kStages);
  constexpr uint32_t kStageTx = kWRows * kBlock + kTok * kBlock + 2 * kAtomBytes;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  S& smem = *reinterpret_cast<S*>(smem_raw + ((1024u - (ptx::to_shared(smem_raw) & 1023u)) & 1023u));
  const uint32_t warp_id = __shfl_sync(warp::kFullMask, threadIdx.x / 32, 0);
  const uint32_t lane_id = get_lane_id();

  const uint32_t sk = blockIdx.x;
  const uint32_t w_tile = blockIdx.y;
  const uint32_t num_k_tiles = p.num_k_tiles;
  const uint32_t k_start = (num_k_tiles * sk) / kSplitK;
  const uint32_t k_end = (num_k_tiles * (sk + 1u)) / kSplitK;
  const uint32_t k_count = k_end - k_start;

  const auto w_row = static_cast<int32_t>(w_tile * kWRows);
  const uint8_t* w_sf_base = p.w_sf + (size_t(w_tile) * num_k_tiles + k_start) * kAtomBytes;
  const uint8_t* x_sf_base = p.x_sf + size_t(k_start) * kAtomBytes;
  const uint32_t pre_stages = kStages < k_count ? kStages : k_count;
  const bool need_empty = k_count > kStages;

  if (warp_id == WARP_MMA) {
    tcgen05::alloc(&smem.tmem_base, kTmemCols);
    tcgen05::fence_before_thread_sync();
  } else if (warp_id == WARP_TMA && lane_id == 0) {
    for (uint32_t s = 0; s < kStages; ++s) {
      ptx::mbar_init(&smem.full[s], 1);
      if (need_empty) ptx::mbar_init(&smem.empty[s], 1);
    }
    ptx::mbar_init(&smem.tmem_done, 1);
    ptx::fence_barrier_init();
    ptx::prefetch_tensormap(w_map);
    ptx::prefetch_tensormap(x_map);
    for (uint32_t i = 0; i < pre_stages; ++i) {
      const auto k0 = static_cast<int32_t>((k_start + i) * kBlock);
      ptx::mbar_arrive_expect_tx(&smem.full[i], kStageTx);
      tma_load_2d_evict_first(ptx::to_shared(smem.w[i]), w_map, k0, w_row, &smem.full[i]);
      ptx::cp_async_bulk_g2s(smem.sfa[i], w_sf_base + size_t(i) * kAtomBytes, kAtomBytes, &smem.full[i]);
    }
  }
  __syncthreads();
  tcgen05::fence_after_thread_sync();
  const uint32_t tmem_base = smem.tmem_base;

  if (warp_id == WARP_TMA) {
    PDLWaitPrimary<kUsePDL>();
    PDLTriggerSecondary<kUsePDL>();
    if (warp::elect_one_lane()) {
      Ring<kStages> ring;
      for (uint32_t i = 0; i < k_count; ++i) {
        uint64_t* bar = &smem.full[ring.stage];
        const auto k0 = static_cast<int32_t>((k_start + i) * kBlock);
        if (i >= pre_stages) {
          ptx::mbar_wait_parity(&smem.empty[ring.stage], ring.phase ^ 1);
          ptx::mbar_arrive_expect_tx(bar, kStageTx);
          tma_load_2d_evict_first(ptx::to_shared(smem.w[ring.stage]), w_map, k0, w_row, bar);
          ptx::cp_async_bulk_g2s(smem.sfa[ring.stage], w_sf_base + size_t(i) * kAtomBytes, kAtomBytes, bar);
        }
        ptx::cp_async_bulk_tensor_2d(ptx::to_shared(smem.x[ring.stage]), x_map, k0, 0, bar);
        ptx::cp_async_bulk_g2s(smem.sfb[ring.stage], x_sf_base + size_t(i) * kAtomBytes, kAtomBytes, bar);
        ring.advance();
      }
    }
  } else if (warp_id == WARP_MMA) {
    Ring<kStages> ring;
    const auto idesc = Desc::make_instr_desc_mxf8<kWRows, kTok>();
    for (uint32_t i = 0; i < k_count; ++i) {
      ptx::mbar_wait_parity(&smem.full[ring.stage], ring.phase);
      tcgen05::fence_after_thread_sync();
      if (warp::elect_one_lane()) {
        const uint32_t sf_col_a = tmem_base + kSfBase + ring.stage * 8u;
        const uint32_t sf_col_b = sf_col_a + 4u;
        tcgen05::cp_32x128b_warpx4(sf_col_a, Desc::make_desc_sf_chunk(smem.sfa[ring.stage]).bits);
        tcgen05::cp_32x128b_warpx4(sf_col_b, Desc::make_desc_sf_chunk(smem.sfb[ring.stage]).bits);
        const auto a0 = Desc::make_desc_kmajor_sw128(smem.w[ring.stage]);
        const auto b0 = Desc::make_desc_kmajor_sw128(smem.x[ring.stage]);
#pragma unroll
        for (uint32_t kk = 0; kk < 4; ++kk) {
          tcgen05::mma_mxf8_ss(
              tmem_base,
              a0.advance_bytes(kk * 32u).bits,
              b0.advance_bytes(kk * 32u).bits,
              idesc.with_sf_id(kk).bits,
              sf_col_a,
              sf_col_b,
              (i | kk) != 0);
        }
        if (need_empty && i + kStages < k_count) {
          tcgen05::commit(&smem.empty[ring.stage]);
        }
      }
      ring.advance();
    }
    if (warp::elect_one_lane()) {
      tcgen05::commit(&smem.tmem_done);
    }
  } else {
    ptx::mbar_wait_parity(&smem.tmem_done, 0);
    tcgen05::fence_after_thread_sync();
    float acc[kTok];
    if (k_count > 0) {
      tcgen05::ld_32x32b<kTok>(tmem_base + ((warp_id * 32u) << 16), acc);
      tcgen05::wait_ld();
    } else {
#pragma unroll
      for (uint32_t j = 0; j < kTok; ++j)
        acc[j] = 0.0f;
    }

    const uint32_t row_in_tile = warp_id * 32u + lane_id;
    if constexpr (kSplitK == 1) {
      epilogue(smem, acc, row_in_tile, w_tile);
    } else {
      // Reuse smem.w[0..] (16 KB for kTok<=32, 32 KB / 2 stages for kTok==64) for cluster DSM reduction after all MMAs
      // finished.
      auto* red = reinterpret_cast<float4*>(smem.w[0]) + size_t(row_in_tile) * (kTok / 4u);
      if (sk != 0) {
#pragma unroll
        for (uint32_t c = 0; c < kTok / 4u; ++c) {
          red[c] = make_float4(acc[4 * c], acc[4 * c + 1], acc[4 * c + 2], acc[4 * c + 3]);
        }
      }
      barrier_cluster_arrive_release();
      barrier_cluster_wait_acquire();
      if (sk == 0) {
        const uint32_t base_addr = ptx::to_shared(red);
#pragma unroll
        for (uint32_t r = 1; r < kSplitK; ++r) {
          const uint32_t peer_addr = mapa_shared(base_addr, r);
#pragma unroll
          for (uint32_t c = 0; c < kTok / 4u; ++c) {
            const float4 v = ld_shared_cluster_v4(peer_addr + c * 16u);
            acc[4 * c + 0] += v.x;
            acc[4 * c + 1] += v.y;
            acc[4 * c + 2] += v.z;
            acc[4 * c + 3] += v.w;
          }
        }
        epilogue(smem, acc, row_in_tile, w_tile);
      }
      barrier_cluster_arrive_relaxed();
      barrier_cluster_wait_acquire();
    }
  }

  if constexpr (kSplitK > 1) {
    if (warp_id >= WARP_TMA) {
      barrier_cluster_arrive_release();
      barrier_cluster_wait_acquire();
      barrier_cluster_arrive_relaxed();
      barrier_cluster_wait_acquire();
    }
  }

  __syncthreads();
  if (warp_id == WARP_MMA) {
    tcgen05::fence_after_thread_sync();
    tcgen05::dealloc(tmem_base, kTmemCols);
  }
}

template <
    uint32_t kTok,
    uint32_t kStages,
    uint32_t kSplitK,
    bool kUsePDL,
    uint32_t kWorldSize,
    bool kMulticast,
    uint32_t kMinBlocks,
    bool kTwoShot = false>
__global__ void __launch_bounds__(kThreads, kMinBlocks) mxfp8_small_m_gemm_push_kernel(
    const __grid_constant__ CUtensorMap w_map,
    const __grid_constant__ CUtensorMap x_map,
    const __grid_constant__ Params<kWorldSize> p) {
  constexpr uint32_t kOutStage = (kSplitK > 1) ? ((kTok == 64u) ? 2u : 1u) : 0u;
  static_assert(kStages > kOutStage, "kStages must leave a non-overlapping smem.w slot for s_out");
  run_mainloop<kTok, kStages, kSplitK, kUsePDL>(
      &w_map,
      &x_map,
      p,
      [&](Smem<kTok, kStages>& smem, const float (&acc)[kTok], uint32_t row_in_tile, uint32_t w_tile) {
        auto* s_out = reinterpret_cast<bf16_t(*)[kWRows]>(smem.w[kOutStage]);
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

struct TmaMaps {
  CUtensorMap w_map;
  CUtensorMap x_map;
};

template <uint32_t kTok>
inline TmaMaps make_tma_maps(const void* w_ptr, const void* x_ptr, int64_t m, int64_t n, int64_t k) {
  using namespace host;
  const tma::TensorMapParams sw128{.swizzle = CU_TENSOR_MAP_SWIZZLE_128B};
  const auto uk = static_cast<uint64_t>(k);
  const auto w_map = tma::make_map(
      w_ptr, CU_TENSOR_MAP_DATA_TYPE_UINT8, {uk, static_cast<uint64_t>(n)}, {uk}, {kBlock, kWRows}, sw128);
  const auto x_map =
      tma::make_map(x_ptr, CU_TENSOR_MAP_DATA_TYPE_UINT8, {uk, static_cast<uint64_t>(m)}, {uk}, {kBlock, kTok}, sw128);
  return {w_map, x_map};
}

template <uint32_t kTok, uint32_t kStages, uint32_t kSplitK, bool kUsePDL, auto kKernel, typename ParamsT>
inline void launch_kernel(
    DLDevice dev, uint32_t num_n_tiles, const CUtensorMap& w_map, const CUtensorMap& x_map, const ParamsT& params) {
  using namespace host;
  constexpr uint32_t kSmem = sizeof(Smem<kTok, kStages>) + 1024;
  runtime::set_max_dynamic_smem_per_device<kKernel>(dev, kSmem);
  if constexpr (kSplitK > 1) {
    if constexpr (kSplitK > 8) {
      static std::atomic<uint64_t> non_portable_mask{0};
      const uint64_t bit = dev.device_id < 64 ? (1ULL << dev.device_id) : 0ULL;
      if (bit == 0ULL || (non_portable_mask.load(std::memory_order_relaxed) & bit) == 0ULL) {
        CHECK_CUDA(cudaFuncSetAttribute(
            reinterpret_cast<const void*>(kKernel), cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
        if (bit != 0ULL) non_portable_mask.fetch_or(bit, std::memory_order_relaxed);
      }
    }
    LaunchKernel(dim3{kSplitK, num_n_tiles}, kThreads, dev, kSmem)
        .config({.use_pdl = kUsePDL, .cluster_dim = dim3{kSplitK}})(kKernel, w_map, x_map, params);
  } else {
    LaunchKernel(dim3{1u, num_n_tiles}, kThreads, dev, kSmem)
        .config({.use_pdl = kUsePDL})(kKernel, w_map, x_map, params);
  }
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
  namespace dev_push = device::mxfp8_small_m_gemm_push;
  using dev_push::mxfp8_small_m_gemm_push_kernel;
  using dev_push::Params;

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
  CHECK_HOST(m >= 1 && m <= kTok && n >= dev_push::kWRows && n % dev_push::kWRows == 0 && k % dev_push::kBlock == 0);
  CHECK_HOST(ld_out.unwrap() == n);
  const auto& push = ref.get()->get_push_obj();
  CHECK_HOST(push.world_size == kWorldSize) << "communicator holds " << push.world_size << " ranks";
  const int64_t nbytes = m * n * static_cast<int64_t>(sizeof(bf16_t));
  CHECK_HOST(nbytes <= push.slot_bytes) << nbytes << " bytes exceed the push slot";

  const uint32_t num_k_tiles = static_cast<uint32_t>(k / dev_push::kBlock);
  const uint32_t num_n_tiles = static_cast<uint32_t>(n / dev_push::kWRows);
  CHECK_HOST(static_cast<int64_t>(w_scale.size(0)) >= int64_t(num_n_tiles) * num_k_tiles * dev_push::kAtomBytes);
  CHECK_HOST(static_cast<int64_t>(x_scale.size(0)) >= int64_t(num_k_tiles) * dev_push::kAtomBytes);
  const DLDevice dev = device.unwrap();

  const auto maps = dev_push::make_tma_maps<kTok>(w.data_ptr(), x.data_ptr(), m, n, k);
  const auto ws = push.get_workspace<kWorldSize>(nbytes);
  const Params<kWorldSize> params{
      dev_push::BaseParams{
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
      dev_push::launch_kernel<
          kTok,
          kStages,
          kSplitK,
          kUsePDL,
          mxfp8_small_m_gemm_push_kernel<kTok, kStages, kSplitK, kUsePDL, kWorldSize, true, kMinBlocks, false>>(
          dev, num_n_tiles, maps.w_map, maps.x_map, params);
      return;
    }
  }
  dev_push::launch_kernel<
      kTok,
      kStages,
      kSplitK,
      kUsePDL,
      mxfp8_small_m_gemm_push_kernel<kTok, kStages, kSplitK, kUsePDL, kWorldSize, false, kMinBlocks, kTwoShot>>(
      dev, num_n_tiles, maps.w_map, maps.x_map, params);
}

}  // namespace sglang
