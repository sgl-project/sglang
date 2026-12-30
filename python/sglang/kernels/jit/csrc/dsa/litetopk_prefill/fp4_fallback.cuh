// PDL-chained exact fallback kernel for FP4 (MX e2m1) + BF16 DSA prefill indexer top-k (SM100).
//
// Very rare slow path (slab/bank overflow or under-selection; 0% on typical serving traffic).
// Intentionally kept simple -- do not over-optimize at the cost of complexity or fast-path overhead.
// Preserves the exact two-accumulator bf16 FMA order of `fp4_indexer.cuh` / DeepGEMM.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>
#include <sgl_kernel/ptx/tcgen05.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include "fallback_common.cuh"
#include <cstdint>
#include <cuda.h>

namespace sglang {

struct Fp4FallbackParams {
  const uint32_t* __restrict__ q_sf;        // [rows, heads] packed 4x UE8M0
  const uint32_t* __restrict__ kv_sf;       // [keys] packed 4x UE8M0
  const bf16_t* __restrict__ weights;       // [rows, heads]
  const int32_t* __restrict__ ks;           // [rows]
  const int32_t* __restrict__ ke;           // [rows]
  const int32_t* __restrict__ out_offsets;  // nullable [rows]
  const int32_t* __restrict__ fallback_rows;
  uint32_t* __restrict__ fallback_state;  // [4]: {fallback_count, next_work, clusters_done, 0}
  uint32_t* __restrict__ scratch;         // [num_clusters * kClusterSize * kScratchWordsPerCta]
  int32_t* __restrict__ out;              // [rows, topk]
  int64_t out_stride;
  uint32_t num_keys;
  uint32_t num_clusters;
};

namespace device::litetopk_fallback {

template <uint32_t kNumHeads, uint32_t kTopK, uint32_t kClusterSize_ = kDefaultClusterSize, bool kDeterministic = false>
struct Fp4FallbackImpl {
  static_assert(kNumHeads == 32 || kNumHeads == 64);
  static_assert(kTopK == 512 || kTopK == 1024 || kTopK == 2048);
  static_assert(kClusterSize_ >= 1 && kClusterSize_ <= 8);

  static constexpr uint32_t kClusterSize = kClusterSize_;
  static constexpr uint32_t kHeadDim = 128;
  static constexpr uint32_t kKeyBytes = 64;
  static constexpr uint32_t UMMA_M = kTileKeys;
  static constexpr uint32_t UMMA_N = kNumHeads;
  static constexpr uint32_t kTileBytes = kTileKeys * kKeyBytes;
  static constexpr uint32_t kQBytes = kNumHeads * kKeyBytes;
  static constexpr uint32_t kNumKVStages = 4;
  static constexpr uint32_t kNumTmemStages = 4;
  static constexpr uint32_t kSfQCol = kNumTmemStages * UMMA_N;
  static constexpr uint32_t kSfKvCol = kSfQCol + 4;
  static constexpr uint32_t kNumTmemCols = kNumHeads == 32 ? 256u : 512u;
  static_assert(kSfKvCol + 4 * kNumKVStages <= kNumTmemCols);
  static_assert(kQBytes % 1024 == 0);

  using tcgen05 = device::ptx::TCGen05<1>;
  enum Role { WARP_LOAD = kNumMathWarps, WARP_MMA = kNumMathWarps + 1 };

  struct Smem {
    alignas(1024) uint8_t kv[kNumKVStages][kTileBytes];
    alignas(1024) uint8_t q[kQBytes];
    alignas(128) uint32_t sf_kv[kNumKVStages][kTileKeys];
    alignas(128) uint32_t sf_q[128];
    alignas(16) bf16x2_t weights[kNumHeads / 2];
    FallbackRadixSmem radix;
    uint64_t q_full;
    uint64_t full_kv[kNumKVStages];
    uint64_t empty_kv[kNumKVStages];
    uint64_t full_tmem[kNumTmemStages];
    uint64_t empty_tmem[kNumTmemStages];
    uint32_t tmem_base;
  };
  static constexpr uint32_t kSmemBytes = sizeof(Smem);

  SGL_DEVICE static void load_warp(
      const Fp4FallbackParams& params,
      const CUtensorMap& tmap_kv,
      Smem& smem,
      Ring<kNumKVStages>& kv_ring,
      uint32_t chunk_gkey0,
      uint32_t num_tiles,
      uint32_t lane_id) {
    const auto kv_sf = assume_global(params.kv_sf);
#pragma unroll 1
    for (uint32_t t = 0; t < num_tiles; ++t) {
      const uint32_t stage = warp::broadcast(kv_ring.stage, 0);
      ptx::mbar_wait_parity(&smem.empty_kv[stage], warp::broadcast(kv_ring.phase ^ 1u, 0));
      const uint32_t bar = warp::broadcast(ptx::to_shared(&smem.full_kv[stage]), 0);
      const uint32_t key0 = warp::broadcast(chunk_gkey0 + t * kTileKeys, 0);
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        const uint32_t key = key0 + j * 32 + lane_id;
        ptx::cp_async_ca_4B(
            ptx::to_shared(&smem.sf_kv[stage][lane_id * 4 + j]), kv_sf + (key < params.num_keys ? key : 0u));
      }
      ptx::cp_async_mbarrier_arrive(bar);
      __syncwarp();
      if (warp::elect_one_lane()) {
        ptx::mbar_arrive_expect_tx(bar, kTileBytes);
        ptx::cp_async_bulk_tensor_2d(ptx::to_shared(smem.kv[stage]), &tmap_kv, 0, static_cast<int32_t>(key0), bar);
      }
      __syncwarp();
      kv_ring.advance();
    }
  }

  SGL_DEVICE static void mma_warp(
      Smem& smem,
      Ring<kNumKVStages>& kv_ring,
      Ring<kNumTmemStages>& tmem_ring,
      uint32_t tmem_base,
      uint32_t num_tiles,
      bool load_sf_q) {
    if (!warp::elect_one_lane()) return;

    const uint32_t idesc_0 = tcgen05::make_instr_desc_mxf4<UMMA_M, UMMA_N>().with_sf_id(0).bits;
    const uint32_t idesc_1 = tcgen05::make_instr_desc_mxf4<UMMA_M, UMMA_N>().with_sf_id(2).bits;
    const auto a_desc_0 = tcgen05::make_desc_kmajor_sw64(smem.kv[0]);
    const auto b_desc_0 = tcgen05::make_desc_kmajor_sw64(smem.q);
    const auto b_desc_1 = b_desc_0.advance_bytes(32);
    const auto sf_kv_desc_0 = tcgen05::make_desc_sf_chunk(smem.sf_kv[0]);
    const uint32_t taddr_sfb = tmem_base + kSfQCol;

    if (load_sf_q) {
      tcgen05::fence_after_thread_sync();
      tcgen05::cp_32x128b_warpx4(taddr_sfb, tcgen05::make_desc_sf_chunk(smem.sf_q).bits);
    }
#pragma unroll 1
    for (uint32_t t = 0; t < num_tiles; ++t) {
      const uint32_t stage = kv_ring.stage;
      ptx::mbar_wait_parity(&smem.full_kv[stage], kv_ring.phase);
      tcgen05::fence_after_thread_sync();
      ptx::fence_proxy_async_shared();  // cp.async sf_kv writes before UTCCP
      const uint32_t taddr_sfa = tmem_base + kSfKvCol + stage * 4;
      tcgen05::cp_32x128b_warpx4(taddr_sfa, sf_kv_desc_0.advance_bytes(stage * kTileKeys * 4u).bits);

      const uint32_t ts = tmem_ring.stage;
      ptx::mbar_wait_parity(&smem.empty_tmem[ts], tmem_ring.phase ^ 1u);
      tcgen05::fence_after_thread_sync();
      const uint32_t tmem_d = tmem_base + ts * UMMA_N;
      const auto a_0 = a_desc_0.advance_bytes(stage * kTileBytes);
      const auto a_1 = a_0.advance_bytes(32);
      tcgen05::mma_mxf4_ss(tmem_d, a_0.bits, b_desc_0.bits, idesc_0, taddr_sfa, taddr_sfb, 0);
      tcgen05::mma_mxf4_ss(tmem_d, a_1.bits, b_desc_1.bits, idesc_1, taddr_sfa, taddr_sfb, 1);
      tcgen05::commit(&smem.empty_kv[stage]);
      tcgen05::commit(&smem.full_tmem[ts]);
      kv_ring.advance();
      tmem_ring.advance();
    }
    tcgen05::fence_before_thread_sync();
  }

  SGL_DEVICE static void math_warps(
      Smem& smem,
      Ring<kNumTmemStages>& tmem_ring,
      uint32_t* cta_scratch,
      uint32_t taddr_math,
      uint32_t tx,
      uint32_t chunk_len,
      uint32_t num_tiles) {
    void* const logits_raw = assume_global(cta_scratch + kScratchLogitsOff);
#pragma unroll 1
    for (uint32_t t = 0; t < num_tiles; ++t) {
      const uint32_t ts = tmem_ring.stage;
      ptx::mbar_wait_parity(&smem.full_tmem[ts], tmem_ring.phase);
      tcgen05::fence_after_thread_sync();
      float acc[kNumHeads];
      tcgen05::ld_32x32b<kNumHeads>(taddr_math + ts * UMMA_N, acc);
      tcgen05::wait_ld();
      tcgen05::fence_before_thread_sync();
      if (warp::elect_one_lane()) ptx::mbar_arrive(&smem.empty_tmem[ts]);
      __syncwarp();

      // Exact two-accumulator bf16 FMA order matching fp4_indexer.cuh and DeepGEMM bit-for-bit.
      bf16x2_t sum_0 = __floats2bfloat162_rn(0.0f, 0.0f);
      bf16x2_t sum_1 = sum_0;
#pragma unroll
      for (uint32_t p = 0; p < kNumHeads / 2; p += 2) {
        AlignedVector<bf16x2_t, 2> wv;
        wv.load(smem.weights + p);
        const auto a_0 = ptx::cvt_rn_relu_bf16x2(acc[2 * p + 1], acc[2 * p + 0]);
        const auto a_1 = ptx::cvt_rn_relu_bf16x2(acc[2 * p + 3], acc[2 * p + 2]);
        sum_0 = __hfma2(a_0, wv[0], sum_0);
        sum_1 = __hfma2(a_1, wv[1], sum_1);
      }
      const auto sum = __hadd2_rn(sum_0, sum_1);
      const bf16x2_t total = __hadd2_rn(__low2bfloat162(sum), __high2bfloat162(sum));
      const uint32_t raw16 = __bfloat16_as_ushort(__low2bfloat16(total));
      const uint16_t key = static_cast<uint16_t>(topk_cands::bf16_order_key<true, true>(raw16));
      const uint32_t key_in_chunk = t * kTileKeys + tx;
      if (key_in_chunk < chunk_len) {
        store_as<uint16_t>(logits_raw, key, key_in_chunk);
      }
      tmem_ring.advance();
    }
  }

  SGL_DEVICE static void
  run(const Fp4FallbackParams& params, const CUtensorMap& tmap_q, const CUtensorMap& tmap_kv, Smem& smem) {
    // `fallback_state[0]` and `fallback_rows` are written by `fp4_indexer`, which completed
    // before `topk_candidates_bf16` passed its `PDLWaitPrimary` and triggered PDL.
    const uint32_t total_fb = assume_global(params.fallback_state)[0];
    if (total_fb == 0) return;

    const uint32_t tx = threadIdx.x;
    const uint32_t warp_id = warp::broadcast(tx / kWarpThreads, 0);
    const uint32_t lane_id = get_lane_id();
    const uint32_t cta_rank = ptx::cluster_ctarank();
    const uint32_t cluster_id = blockIdx.x / kClusterSize;

    // One-time TMEM allocation, mbarrier init, and tensormap prefetch (only when total_fb > 0).
    if (warp_id == 0) {
      tcgen05::alloc(&smem.tmem_base, kNumTmemCols);
      tcgen05::fence_before_thread_sync();
    } else if (warp_id == 1 && warp::elect_one_lane()) {
      ptx::mbar_init(&smem.q_full, 1);
#pragma unroll
      for (uint32_t i = 0; i < kNumKVStages; ++i) {
        ptx::mbar_init(&smem.full_kv[i], 1);
        ptx::mbar_init(&smem.empty_kv[i], 1);
      }
#pragma unroll
      for (uint32_t i = 0; i < kNumTmemStages; ++i) {
        ptx::mbar_init(&smem.full_tmem[i], 1);
        ptx::mbar_init(&smem.empty_tmem[i], kNumMathWarps);
      }
      ptx::fence_barrier_init();
    } else if (warp_id == 2 && warp::elect_one_lane()) {
      ptx::prefetch_tensormap(&tmap_q);
      ptx::prefetch_tensormap(&tmap_kv);
    }
    __syncthreads();
    tcgen05::fence_after_thread_sync();
    const uint32_t tmem_base = smem.tmem_base;
    const uint32_t taddr_math = tmem_base + ((warp_id * kWarpThreads) << 16);

    uint32_t q_phase = 0;
    Ring<kNumKVStages> kv_ring;
    Ring<kNumTmemStages> tmem_ring;

    const auto cluster_scratch =
        assume_global(params.scratch) + static_cast<int64_t>(cluster_id * kClusterSize) * kScratchWordsPerCta;
    const auto cta_scratch = cluster_scratch + static_cast<int64_t>(cta_rank) * kScratchWordsPerCta;

    // Wait for primary before any write to `scratch` (which may reuse primary memory via the
    // caching allocator) or `out`.
    PDLWaitPrimary<true>();

    for (;;) {
      if (cta_rank == 0 && tx == 0) {
        smem.radix.cluster_work_idx = atomicAdd(&assume_global(params.fallback_state)[1], 1u);
      }
      cluster_sync<kClusterSize>();
      uint32_t work_idx = 0;
      if (lane_id == 0) {
        if constexpr (kClusterSize > 1) {
          work_idx = (cta_rank == 0) ? smem.radix.cluster_work_idx
                                     : ptx::ld_shared_cluster_u32(ptx::mapa_shared(&smem.radix.cluster_work_idx, 0));
        } else {
          work_idx = smem.radix.cluster_work_idx;
        }
      }
      work_idx = warp::broadcast(work_idx, 0);
      if (work_idx >= total_fb) break;

      const uint32_t row = static_cast<uint32_t>(assume_global(params.fallback_rows)[work_idx]);
      const uint32_t row_ks = min(static_cast<uint32_t>(max(assume_global(params.ks)[row], 0)), params.num_keys);
      const uint32_t row_ke =
          max(min(static_cast<uint32_t>(max(assume_global(params.ke)[row], 0)), params.num_keys), row_ks);
      const uint32_t row_len = row_ke - row_ks;
      const int32_t off = params.out_offsets != nullptr ? assume_global(params.out_offsets)[row] : 0;
      const auto out_row = assume_global(params.out) + static_cast<int64_t>(row) * params.out_stride;

      if (row_len <= kTopK) {
        if (cta_rank == 0) {
          for (uint32_t t = tx; t < kTopK; t += kBlockSize) {
            out_row[t] = t < row_len ? static_cast<int32_t>(t) + off : -1;
          }
        }
        cluster_sync<kClusterSize>();
        continue;
      }

      const uint32_t slice_lo = static_cast<uint32_t>((static_cast<uint64_t>(row_len) * cta_rank) / kClusterSize);
      const uint32_t slice_hi = static_cast<uint32_t>((static_cast<uint64_t>(row_len) * (cta_rank + 1)) / kClusterSize);
      uint32_t best_cnt = 0;

      if (slice_lo < slice_hi) {
        // Load Q[row] via 3D TMA (64 B-swizzled K-major), q_sf in UTCCP layout, and bf16 weights once per row.
        if (warp_id == 0 && warp::elect_one_lane()) {
          ptx::mbar_arrive_expect_tx(&smem.q_full, kQBytes);
          ptx::cp_async_bulk_tensor_3d(ptx::to_shared(smem.q), &tmap_q, 0, 0, static_cast<int32_t>(row), &smem.q_full);
        }
        if (tx < 128) {
          const uint32_t r = tx >> 2;
          const uint32_t j = tx & 3u;
          const uint32_t h = j * 32 + r;
          smem.sf_q[tx] = h < kNumHeads ? assume_global(params.q_sf)[static_cast<int64_t>(row) * kNumHeads + h] : 0u;
        }
        if (tx < kNumHeads / 2) {
          smem.weights[tx] =
              load_as<bf16x2_t>(assume_global(params.weights) + static_cast<int64_t>(row) * kNumHeads, tx);
        }
        ptx::fence_proxy_async_shared();
        if (warp_id == 0) ptx::mbar_wait_parity(&smem.q_full, q_phase);
        q_phase ^= 1u;
        __syncthreads();

        // Chunked Phase 1 (warp-specialized tcgen05 indexer -> L2-hot workspace) + Phase 2 (11b+5b radix top-k).
        for (uint32_t chunk_rel = slice_lo; chunk_rel < slice_hi; chunk_rel += kChunkKeys) {
          const uint32_t chunk_len = min(kChunkKeys, slice_hi - chunk_rel);
          const uint32_t num_tiles = div_ceil(chunk_len, kTileKeys);
          const uint32_t chunk_gkey0 = row_ks + chunk_rel;

          if (warp_id < kNumMathWarps) {
            math_warps(smem, tmem_ring, cta_scratch, taddr_math, tx, chunk_len, num_tiles);
          } else if (warp_id == WARP_LOAD) {
            load_warp(params, tmap_kv, smem, kv_ring, chunk_gkey0, num_tiles, lane_id);
          } else if (warp_id == WARP_MMA) {
            mma_warp(smem, kv_ring, tmem_ring, tmem_base, num_tiles, chunk_rel == slice_lo);
          }
          __syncthreads();

          cta_merge_chunk_topk<uint16_t, 16, kTopK, kDeterministic>(
              smem.radix, cta_scratch, tx, warp_id, lane_id, chunk_rel, chunk_len, best_cnt);
        }
      }

      if (tx == 0) assume_global(cta_scratch)[kScratchMetaOff] = best_cnt;
      cluster_sync<kClusterSize>();

      if (cta_rank == 0) {
        cluster_merge_and_write_out<16, kTopK, kClusterSize, kDeterministic>(
            smem.radix, cluster_scratch, out_row, off, tx, warp_id, lane_id);
      }
      cluster_sync<kClusterSize>();
    }

    cluster_sync<kClusterSize>();
    if (warp_id == 1) {
      tcgen05::fence_after_thread_sync();
      tcgen05::dealloc(tmem_base, kNumTmemCols);
    }
    if (cta_rank == 0 && tx == 0) {
      __threadfence();
      const auto st = assume_global(params.fallback_state);
      if (atomicAdd(&st[2], 1u) + 1u == params.num_clusters) {
        ptx::fence_acquire_gpu();
        st[0] = 0;
        st[1] = 0;
        st[2] = 0;
      }
    }
  }
};

template <typename Impl>
__global__ void __cluster_dims__(Impl::kClusterSize, 1, 1) __launch_bounds__(kBlockSize, 1) fp4_fallback_kernel(
    const __grid_constant__ Fp4FallbackParams params,
    const __grid_constant__ CUtensorMap tmap_q,
    const __grid_constant__ CUtensorMap tmap_kv) {
  alignas(1024) extern __shared__ uint8_t smem_raw[];
  Impl::run(params, tmap_q, tmap_kv, *reinterpret_cast<typename Impl::Smem*>(smem_raw));
}

}  // namespace device::litetopk_fallback

template <
    uint32_t kNumHeads,
    uint32_t kTopK,
    uint32_t kClusterSize = device::litetopk_fallback::kDefaultClusterSize,
    bool kDeterministic = false>
struct Fp4FallbackKernel {
  using Impl = device::litetopk_fallback::Fp4FallbackImpl<kNumHeads, kTopK, kClusterSize, kDeterministic>;
  static constexpr auto kernel = device::litetopk_fallback::fp4_fallback_kernel<Impl>;

  static void
  run(const tvm::ffi::TensorView q_fp4,
      const tvm::ffi::TensorView q_sf,
      const tvm::ffi::TensorView kv_fp4,
      const tvm::ffi::TensorView kv_sf,
      const tvm::ffi::TensorView weights,
      const tvm::ffi::TensorView ks,
      const tvm::ffi::TensorView ke,
      const tvm::ffi::Optional<tvm::ffi::TensorView> out_offsets,
      const tvm::ffi::TensorView fallback_rows,
      const tvm::ffi::TensorView fallback_state,
      const tvm::ffi::TensorView scratch,
      const tvm::ffi::TensorView out) {
    using namespace host;
    using namespace device::litetopk_fallback;
    auto R = SymbolicSize{"rows"};
    auto K = SymbolicSize{"keys"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();

    TensorMatcher({R, kNumHeads, Impl::kKeyBytes})  // q_fp4
        .with_dtype<int8_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(q_fp4);
    TensorMatcher({R, kNumHeads})  // q_sf
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(q_sf);
    TensorMatcher({K, Impl::kKeyBytes})  // kv_fp4
        .with_dtype<int8_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(kv_fp4);
    TensorMatcher({K})  // kv_sf
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(kv_sf);
    TensorMatcher({R, kNumHeads})  // weights
        .with_dtype<bf16_t>()
        .with_device(device_)
        .ensure_alignment(4)
        .verify(weights);
    TensorMatcher({R})  // ks, ke
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(ks)
        .verify(ke);
    TensorMatcher({-1})  // fallback_rows
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(fallback_rows);
    TensorMatcher({4})  // fallback_state
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(fallback_state);
    TensorMatcher({-1})  // scratch
        .with_dtype<int32_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(scratch);
    TensorMatcher({R, kTopK})  // out
        .with_strides({-1, 1})
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(out);
    if (out_offsets.has_value()) {
      TensorMatcher({R})  // out_offsets
          .with_dtype<int32_t>()
          .with_device(device_)
          .verify(out_offsets.value());
    }

    const auto num_rows = R.unwrap();
    const auto num_keys = K.unwrap();
    CHECK_HOST(fallback_rows.size(0) >= num_rows) << "fallback_rows too small";
    if (num_rows == 0) return;
    CHECK_HOST(num_rows <= INT32_MAX) << "num_rows out of range: " << num_rows;
    CHECK_HOST(num_keys > 0 && num_keys <= INT32_MAX) << "num_keys out of range: " << num_keys;

    const auto device = device_.unwrap();
    const uint32_t num_clusters =
        host::litetopk_fallback::get_fallback_clusters<kernel, kClusterSize>(device, Impl::kSmemBytes);
    const int64_t need_scratch = static_cast<int64_t>(num_clusters) * kClusterSize * kScratchWordsPerCta;
    CHECK_HOST(scratch.size(0) >= need_scratch)
        << "fallback scratch too small: " << scratch.size(0) << " < " << need_scratch;

    const auto tmap_q = tma::make_map(
        q_fp4.data_ptr(),
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        {Impl::kKeyBytes, kNumHeads, static_cast<uint64_t>(num_rows)},
        {Impl::kKeyBytes, static_cast<uint64_t>(kNumHeads) * Impl::kKeyBytes},
        {Impl::kKeyBytes, kNumHeads, 1},
        {.swizzle = CU_TENSOR_MAP_SWIZZLE_64B});
    const auto tmap_kv = tma::make_map(
        kv_fp4.data_ptr(),
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        {Impl::kKeyBytes, static_cast<uint64_t>(num_keys)},
        {Impl::kKeyBytes},
        {Impl::kKeyBytes, kTileKeys},
        {.swizzle = CU_TENSOR_MAP_SWIZZLE_64B});
    const auto params = Fp4FallbackParams{
        .q_sf = static_cast<const uint32_t*>(q_sf.data_ptr()),
        .kv_sf = static_cast<const uint32_t*>(kv_sf.data_ptr()),
        .weights = static_cast<const bf16_t*>(weights.data_ptr()),
        .ks = static_cast<const int32_t*>(ks.data_ptr()),
        .ke = static_cast<const int32_t*>(ke.data_ptr()),
        .out_offsets = out_offsets.has_value() ? static_cast<const int32_t*>(out_offsets.value().data_ptr()) : nullptr,
        .fallback_rows = static_cast<const int32_t*>(fallback_rows.data_ptr()),
        .fallback_state = static_cast<uint32_t*>(fallback_state.data_ptr()),
        .scratch = static_cast<uint32_t*>(scratch.data_ptr()),
        .out = static_cast<int32_t*>(out.data_ptr()),
        .out_stride = out.stride(0),
        .num_keys = static_cast<uint32_t>(num_keys),
        .num_clusters = num_clusters,
    };

    LaunchKernel(num_clusters * kClusterSize, kBlockSize, device, Impl::kSmemBytes)
        .config({.use_pdl = true})(kernel, params, tmap_q, tmap_kv);
  }
};

}  // namespace sglang
