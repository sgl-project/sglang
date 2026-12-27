// Hopper bf16 GEMM for 1 to 64 activation rows: out[M, N] = x[M, K] @ w[N, K]^T with fp32 accumulation.
//
// The weight bytes bound this shape, so the grid gives every SM an equal share of w to stream. A CTA owns kTileN rows
// of w and one of kSplits slices of K. One warp issues the TMA copies, one warp group runs the MMAs. The CTAs of a
// cluster hold the K slices of the same tile and add their fp32 partial sums through DSMEM in rank order.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>
#include <sgl_kernel/ptx/wgmma.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <optional>

namespace sglang {

/// What a CTA does with its accumulators. kSwiGLU treats w as gate rows then up rows and stores silu(gate) * up.
enum class SmallMEpilogue { kIdentity, kSwiGLU };

template <uint32_t N_, uint32_t K_, uint32_t kTileN_, uint32_t kSplits_, uint32_t kStages_, SmallMEpilogue kEpilogue_>
struct SmallMGemmTrait {
  static constexpr uint32_t N = N_;
  static constexpr uint32_t K = K_;
  static constexpr uint32_t kTileN = kTileN_;
  static constexpr uint32_t kSplits = kSplits_;
  static constexpr uint32_t kStages = kStages_;
  static constexpr bool kGated = kEpilogue_ == SmallMEpilogue::kSwiGLU;

  static constexpr uint32_t kMaxM = 64;
  static constexpr uint32_t kBlockK = 64;  // one 128-byte swizzle span
  static constexpr uint32_t kNumOut = kGated ? N / 2 : N;
  static constexpr uint32_t kOutTile = kGated ? kTileN / 2 : kTileN;
  static constexpr uint32_t kNumTiles = kNumOut / kOutTile;
  static constexpr uint32_t kSteps = K / kSplits / kBlockK;
  static constexpr uint32_t kNumThreads = 5 * device::kWarpThreads;

  static constexpr uint32_t kBytesX = kMaxM * kBlockK * sizeof(bf16_t);
  static constexpr uint32_t kBytesW = kTileN * kBlockK * sizeof(bf16_t);
  static constexpr uint32_t kBytesStage = kBytesX + kBytesW;
  // A rank finishes the rows of 4 / kSplits warps, from the partial sums of every rank.
  static constexpr uint32_t kWarpsPerRank = 4 / kSplits;
  static constexpr uint32_t kChunks = kTileN / 8;  // float4 per lane
  static constexpr uint32_t kInboxVecs = kSplits > 1 ? kSplits* kWarpsPerRank* kChunks* device::kWarpThreads : 0;
  static constexpr uint32_t kBarOffset = kStages * kBytesStage;  // the inbox reuses the stages
  static constexpr uint32_t kSmemBytes = kBarOffset + (2 * kStages + 1) * sizeof(uint64_t);

  static_assert(kNumOut % kOutTile == 0 && N % kTileN == 0);
  static_assert(K % (kSplits * kBlockK) == 0);
  static_assert(kSplits == 1 || kSplits == 2 || kSplits == 4);
  static_assert(kInboxVecs * sizeof(float4) <= kBarOffset);
  static_assert(kBytesW % 1024 == 0, "every stage needs a 1024-byte aligned swizzle base");
};

template <typename Trait, bool kUsePDL>
__global__ __launch_bounds__(Trait::kNumThreads, 1) void hopper_small_m_gemm_kernel(
    const __grid_constant__ CUtensorMap map_x,
    const __grid_constant__ CUtensorMap map_w,
    bf16_t* __restrict__ out,
    const uint32_t m) {
  using namespace device;
  constexpr uint32_t kStages = Trait::kStages;
  constexpr uint32_t kSteps = Trait::kSteps;
  constexpr uint32_t kSplits = Trait::kSplits;
  constexpr uint32_t kChunks = Trait::kChunks;

  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t base = ptx::to_shared(&smem[0]);
  const uint32_t bars = base + Trait::kBarOffset;
  const auto full = [&](uint32_t s) { return bars + 8 * s; };
  const auto empty = [&](uint32_t s) { return bars + 8 * (kStages + s); };
  const uint32_t inbox_bar = bars + 8 * 2 * kStages;
  const auto stage = [&](uint32_t s) { return base + s * Trait::kBytesStage; };

  const uint32_t warp = threadIdx.x / kWarpThreads;
  const uint32_t lane = get_lane_id();
  const uint32_t rank = blockIdx.x % kSplits;
  const uint32_t tile = blockIdx.x / kSplits;

  if (threadIdx.x == 0) {
#pragma unroll
    for (uint32_t s = 0; s < kStages; ++s) {
      ptx::mbar_init(full(s), 1);
      ptx::mbar_init(empty(s), 4);
    }
    if constexpr (kSplits > 1) {
      ptx::mbar_init(inbox_bar, 1);
      ptx::mbar_arrive_expect_tx(inbox_bar, Trait::kInboxVecs * sizeof(float4));
    }
    ptx::fence_barrier_init();
  }
  __syncthreads();
  if (warp == 4) {
    if (lane == 0) {
      const uint64_t once = ptx::createpolicy_evict_first();
      const uint32_t k0 = rank * kSteps * Trait::kBlockK;
      const auto load_w = [&](uint32_t i, uint32_t s) {
        const int32_t k = k0 + i * Trait::kBlockK;
        const uint32_t dst = stage(s) + Trait::kBytesX;
        if constexpr (Trait::kGated) {
          const int32_t row = tile * Trait::kOutTile;
          ptx::cp_async_bulk_tensor_2d_hint(dst, &map_w, k, row, full(s), once);
          ptx::cp_async_bulk_tensor_2d_hint(
              dst + Trait::kBytesW / 2, &map_w, k, row + static_cast<int32_t>(Trait::kNumOut), full(s), once);
        } else {
          ptx::cp_async_bulk_tensor_2d_hint(dst, &map_w, k, tile * Trait::kTileN, full(s), once);
        }
      };
      const auto load_x = [&](uint32_t i, uint32_t s) {
        ptx::cp_async_bulk_tensor_2d(stage(s), &map_x, k0 + i * Trait::kBlockK, 0, full(s));
      };
      constexpr uint32_t kFirst = kSteps < kStages ? kSteps : kStages;
      // The weight does not depend on the previous kernel, so its first stages load before the wait.
#pragma unroll 1
      for (uint32_t i = 0; i < kFirst; ++i) {
        ptx::mbar_arrive_expect_tx(full(i), Trait::kBytesStage);
        load_w(i, i);
      }
      PDLWaitPrimary<kUsePDL>();
      PDLTriggerSecondary<kUsePDL>();
#pragma unroll 1
      for (uint32_t i = 0; i < kFirst; ++i) {
        load_x(i, i);
      }
#pragma unroll 1
      for (uint32_t i = kFirst; i < kSteps; ++i) {
        const uint32_t s = i % kStages;
        ptx::mbar_wait_parity(empty(s), (i / kStages - 1) & 1);
        ptx::mbar_arrive_expect_tx(full(s), Trait::kBytesStage);
        load_w(i, s);
        load_x(i, s);
      }
    }
    __syncwarp();
    if constexpr (kSplits > 1) {
      ptx::bar_cluster_arrive_release();
      ptx::bar_cluster_wait_acquire();
    }
    return;
  }

  float acc[Trait::kTileN / 2];
#pragma unroll
  for (uint32_t i = 0; i < Trait::kTileN / 2; ++i) {
    acc[i] = 0.0f;
  }
  const uint64_t desc_x = ptx::wgmma_desc_sw128(base);
  const uint64_t desc_w = ptx::wgmma_desc_sw128(base + Trait::kBytesX);
  const auto release = [&](uint32_t s) {
    if (lane == 0) ptx::mbar_arrive(empty(s));
  };
#pragma unroll 1
  for (uint32_t i = 0; i < kSteps; ++i) {
    const uint32_t s = i % kStages;
    ptx::mbar_wait_parity(full(s), (i / kStages) & 1);
    const uint32_t offset = s * Trait::kBytesStage;
    ptx::wgmma_fence();
#pragma unroll
    for (uint32_t k = 0; k < Trait::kBlockK / 16; ++k) {
      ptx::wgmma_m64k16_bf16<Trait::kTileN>(
          acc, ptx::wgmma_desc_offset(desc_x, offset + 32 * k), ptx::wgmma_desc_offset(desc_w, offset + 32 * k), true);
    }
    ptx::wgmma_commit();
    ptx::wgmma_wait<1>();
    if (i > 0) release((i - 1) % kStages);
  }
  ptx::wgmma_wait<0>();
  ptx::wgmma_pin(acc);

  // Chunk c holds columns 8 c + 2 (lane % 4) + {0, 1} of rows `row` (x, y) and row + 8 (z, w).
  const auto store = [&](uint32_t row, uint32_t c, float a, float b) {
    if (row < m) {
      const uint32_t col = tile * Trait::kOutTile + 8 * c + 2 * (lane % 4);
      *reinterpret_cast<bf16x2_t*>(out + row * Trait::kNumOut + col) = __floats2bfloat162_rn(a, b);
    }
  };
  const auto silu = [](float v) { return __fdividef(v, 1.0f + __expf(-v)); };
  const auto finish = [&](uint32_t row, uint32_t c, const float4& v, const float4& up) {
    if constexpr (Trait::kGated) {
      store(row, c, silu(v.x) * up.x, silu(v.y) * up.y);
      store(row + 8, c, silu(v.z) * up.z, silu(v.w) * up.w);
    } else {
      store(row, c, v.x, v.y);
      store(row + 8, c, v.z, v.w);
    }
  };
  constexpr uint32_t kOutChunks = Trait::kOutTile / 8;
  const auto chunk = [&](uint32_t c) {
    return make_float4(acc[4 * c], acc[4 * c + 1], acc[4 * c + 2], acc[4 * c + 3]);
  };

  if constexpr (kSplits == 1) {
    const uint32_t row = warp * 16 + lane / 4;
#pragma unroll
    for (uint32_t c = 0; c < kOutChunks; ++c) {
      finish(row, c, chunk(c), Trait::kGated ? chunk(c + kOutChunks) : float4{});
    }
  } else {
    constexpr uint32_t kWarpsPerRank = Trait::kWarpsPerRank;
    const auto slot = [&](uint32_t src, uint32_t wi, uint32_t c) {
      return ((src * kWarpsPerRank + wi) * kChunks + c) * kWarpThreads + lane;
    };
    // Past this barrier no rank reads its stages, so they can receive the partial sums.
    ptx::bar_cluster_arrive_release();
    ptx::bar_cluster_wait_acquire();
    const uint32_t dst = warp / kWarpsPerRank;
    const uint32_t peer_inbox = ptx::mapa_shared(base, dst);
    const uint32_t peer_bar = ptx::mapa_shared(inbox_bar, dst);
#pragma unroll
    for (uint32_t c = 0; c < kChunks; ++c) {
      ptx::st_async_16B(peer_inbox + slot(rank, warp % kWarpsPerRank, c) * 16, chunk(c), peer_bar);
    }
    ptx::mbar_wait_parity_cluster(inbox_bar, 0);
    const auto* inbox = reinterpret_cast<const float4*>(smem);
    const auto total = [&](uint32_t wi, uint32_t c) {
      float4 sum = inbox[slot(0, wi, c)];
#pragma unroll
      for (uint32_t r = 1; r < kSplits; ++r) {
        const float4 v = inbox[slot(r, wi, c)];
        sum = make_float4(sum.x + v.x, sum.y + v.y, sum.z + v.z, sum.w + v.w);
      }
      return sum;
    };
#pragma unroll 1
    for (uint32_t i = warp; i < kWarpsPerRank * kOutChunks; i += 4) {
      const uint32_t wi = i / kOutChunks;
      const uint32_t c = i % kOutChunks;
      const uint32_t row = (rank * kWarpsPerRank + wi) * 16 + lane / 4;
      finish(row, c, total(wi, c), Trait::kGated ? total(wi, c + kOutChunks) : float4{});
    }
  }
}

template <
    uint32_t N,
    uint32_t K,
    uint32_t kTileN,
    uint32_t kSplits,
    uint32_t kStages,
    SmallMEpilogue kEpilogue,
    bool kUsePDL>
struct HopperSmallMGemm {
  using Trait = SmallMGemmTrait<N, K, kTileN, kSplits, kStages, kEpilogue>;

  static void run(const tvm::ffi::TensorView x, const tvm::ffi::TensorView w, const tvm::ffi::TensorView out) {
    using namespace host;
    auto rows = SymbolicSize{"M"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({rows, K})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(x);
    TensorMatcher({N, K})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(w);
    TensorMatcher({rows, Trait::kNumOut})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(4)
        .verify(out);
    const auto m = static_cast<uint32_t>(rows.unwrap());
    CHECK_HOST(m >= 1 && m <= Trait::kMaxM) << "M=" << m << " outside [1, " << Trait::kMaxM << "]";

    const tma::TensorMapParams params{.swizzle = CU_TENSOR_MAP_SWIZZLE_128B};
    constexpr cuuint32_t kRowsW = Trait::kGated ? kTileN / 2 : kTileN;
    const CUtensorMap map_x = tma::make_map(
        x.data_ptr(),
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        {K, m},
        {K * sizeof(bf16_t)},
        {Trait::kBlockK, Trait::kMaxM},
        params);
    const CUtensorMap map_w = tma::make_map(
        w.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, {K, N}, {K * sizeof(bf16_t)}, {Trait::kBlockK, kRowsW}, params);

    constexpr auto kernel = hopper_small_m_gemm_kernel<Trait, kUsePDL>;
    runtime::set_max_dynamic_smem_per_device<kernel>(device.unwrap(), Trait::kSmemBytes);
    const auto cluster = kSplits > 1 ? std::optional{dim3{kSplits, 1, 1}} : std::nullopt;
    LaunchKernel(Trait::kNumTiles * kSplits, Trait::kNumThreads, device.unwrap(), Trait::kSmemBytes)
        .config({.use_pdl = kUsePDL, .cluster_dim = cluster})(
            kernel, map_x, map_w, static_cast<bf16_t*>(out.data_ptr()), m);
  }
};

}  // namespace sglang
