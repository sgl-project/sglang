// PDL-chained exact fallback kernel for FP8 + FP32 DSA prefill indexer top-k (SM100).
//
// Very rare slow path (slab overflow or under-selection; 0% on typical serving traffic).
// Intentionally kept simple -- do not over-optimize at the cost of complexity or fast-path overhead.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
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

struct Fp8FallbackParams {
  const float* __restrict__ weights;        // [rows, heads]
  const float* __restrict__ kv_scale;       // [keys]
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
struct Fp8FallbackImpl {
  static_assert(kNumHeads == 32 || kNumHeads == 64);
  static_assert(kTopK == 512 || kTopK == 1024 || kTopK == 2048);
  static_assert(kClusterSize_ >= 1 && kClusterSize_ <= 8);

  static constexpr uint32_t kClusterSize = kClusterSize_;
  static constexpr uint32_t kHeadDim = 128;
  static constexpr uint32_t UMMA_M = kTileKeys;
  static constexpr uint32_t UMMA_N = kNumHeads;
  static constexpr uint32_t UMMA_K = 32;
  static constexpr uint32_t kTileBytes = kTileKeys * kHeadDim;
  static constexpr uint32_t kQBytes = kNumHeads * kHeadDim;
  static constexpr uint32_t kNumKVStages = 4;
  static constexpr uint32_t kNumTmemStages = 4;
  static constexpr uint32_t kNumTmemCols = kNumTmemStages * UMMA_N;
  static_assert(kQBytes % 1024 == 0);

  using tcgen05 = device::ptx::TCGen05<1>;
  enum Role { WARP_LOAD = kNumMathWarps, WARP_MMA = kNumMathWarps + 1 };

  struct Smem {
    alignas(1024) uint8_t kv[kNumKVStages][kTileBytes];
    alignas(1024) uint8_t q[kQBytes];
    alignas(16) float weights[kNumHeads];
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
      const CUtensorMap& tmap_kv, Smem& smem, Ring<kNumKVStages>& kv_ring, uint32_t chunk_gkey0, uint32_t num_tiles) {
    if (!warp::elect_one_lane()) return;
#pragma unroll 1
    for (uint32_t t = 0; t < num_tiles; ++t) {
      const uint32_t stage = kv_ring.stage;
      ptx::mbar_wait_parity(&smem.empty_kv[stage], kv_ring.phase ^ 1u);
      const auto bar = &smem.full_kv[stage];
      ptx::mbar_arrive_expect_tx(bar, kTileBytes);
      ptx::cp_async_bulk_tensor_2d(
          ptx::to_shared(smem.kv[stage]), &tmap_kv, 0, static_cast<int32_t>(chunk_gkey0 + t * kTileKeys), bar);
      kv_ring.advance();
    }
  }

  SGL_DEVICE static void mma_warp(
      Smem& smem,
      Ring<kNumKVStages>& kv_ring,
      Ring<kNumTmemStages>& tmem_ring,
      uint32_t tmem_base,
      uint32_t num_tiles) {
    if (!warp::elect_one_lane()) return;

    const uint32_t idesc = tcgen05::make_instr_desc_f8<UMMA_M, UMMA_N>().bits;
    const auto a_desc_0 = tcgen05::make_desc_kmajor_sw128(smem.kv[0]);
    const auto b_desc_0 = tcgen05::make_desc_kmajor_sw128(smem.q);

#pragma unroll 1
    for (uint32_t t = 0; t < num_tiles; ++t) {
      const uint32_t stage = kv_ring.stage;
      ptx::mbar_wait_parity(&smem.full_kv[stage], kv_ring.phase);
      const uint32_t ts = tmem_ring.stage;
      ptx::mbar_wait_parity(&smem.empty_tmem[ts], tmem_ring.phase ^ 1u);
      tcgen05::fence_after_thread_sync();
      const uint32_t tmem_d = tmem_base + ts * UMMA_N;
      const auto a_desc = a_desc_0.advance_bytes(stage * kTileBytes);
#pragma unroll
      for (uint32_t k = 0; k < kHeadDim / UMMA_K; ++k) {
        tcgen05::mma_f8_ss(
            tmem_d, a_desc.advance_bytes(k * UMMA_K).bits, b_desc_0.advance_bytes(k * UMMA_K).bits, idesc, k);
      }
      tcgen05::commit(&smem.empty_kv[stage]);
      tcgen05::commit(&smem.full_tmem[ts]);
      kv_ring.advance();
      tmem_ring.advance();
    }
    tcgen05::fence_before_thread_sync();
  }

  SGL_DEVICE static void math_warps(
      const Fp8FallbackParams& params,
      Smem& smem,
      Ring<kNumTmemStages>& tmem_ring,
      uint32_t* cta_scratch,
      uint32_t taddr_math,
      uint32_t tx,
      uint32_t chunk_gkey0,
      uint32_t chunk_len,
      uint32_t num_tiles) {
    const auto kv_scale = assume_global(params.kv_scale);
    const auto logits = assume_global(cta_scratch + kScratchLogitsOff);
#pragma unroll 1
    for (uint32_t t = 0; t < num_tiles; ++t) {
      const uint32_t key_in_chunk = t * kTileKeys + tx;
      const bool valid = key_in_chunk < chunk_len;
      const float scale = valid ? kv_scale[chunk_gkey0 + key_in_chunk] : 0.0f;

      const uint32_t ts = tmem_ring.stage;
      ptx::mbar_wait_parity(&smem.full_tmem[ts], tmem_ring.phase);
      tcgen05::fence_after_thread_sync();
      float acc[kNumHeads];
      tcgen05::ld_32x32b<kNumHeads>(taddr_math + ts * UMMA_N, acc);
      tcgen05::wait_ld();
      tcgen05::fence_before_thread_sync();
      if (warp::elect_one_lane()) ptx::mbar_arrive(&smem.empty_tmem[ts]);
      __syncwarp();

      // Exact 2*relu(x) = x + |x| reduction order matching fp8_indexer(kExactRelu=true) to 0 ULP.
      float2 sum_0 = make_float2(0.0f, 0.0f);
      float2 sum_1 = make_float2(0.0f, 0.0f);
#pragma unroll
      for (uint32_t h = 0; h < kNumHeads; h += 4) {
        AlignedVector<float, 4> wv;
        wv.load(smem.weights + h);
        const float2 r0 =
            math::add_f32x2(make_float2(acc[h + 0], acc[h + 1]), make_float2(fabsf(acc[h + 0]), fabsf(acc[h + 1])));
        const float2 r1 =
            math::add_f32x2(make_float2(acc[h + 2], acc[h + 3]), make_float2(fabsf(acc[h + 2]), fabsf(acc[h + 3])));
        sum_0 = math::fma_f32x2(r0, make_float2(wv[0], wv[1]), sum_0);
        sum_1 = math::fma_f32x2(r1, make_float2(wv[2], wv[3]), sum_1);
      }
      const float2 sum = math::add_f32x2(sum_0, sum_1);
      const float score = (sum.x + sum.y) * (scale * 0.5f);
      const uint32_t key = topk_cands::fp32_order_key<true, true>(score);
      if (valid) logits[key_in_chunk] = key;
      tmem_ring.advance();
    }
  }

  SGL_DEVICE static void
  run(const Fp8FallbackParams& params, const CUtensorMap& tmap_q, const CUtensorMap& tmap_kv, Smem& smem) {
    // `fallback_state[0]` and `fallback_rows` are written by `fp8_indexer`, which completed
    // before `topk_candidates_fp32` passed its `PDLWaitPrimary` and triggered PDL.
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
        // Load Q[row] via 3D TMA (128 B-swizzled K-major) and fp32 weights once per row.
        if (warp_id == 0 && warp::elect_one_lane()) {
          ptx::mbar_arrive_expect_tx(&smem.q_full, kQBytes);
          ptx::cp_async_bulk_tensor_3d(ptx::to_shared(smem.q), &tmap_q, 0, 0, static_cast<int32_t>(row), &smem.q_full);
        }
        if (tx < kNumHeads) {
          smem.weights[tx] = assume_global(params.weights)[static_cast<int64_t>(row) * kNumHeads + tx];
        }
        if (warp_id == 0) ptx::mbar_wait_parity(&smem.q_full, q_phase);
        q_phase ^= 1u;
        __syncthreads();

        // Chunked Phase 1 (warp-specialized tcgen05 indexer -> L2-hot workspace) + Phase 2 (11b+11b+10b radix top-k).
        for (uint32_t chunk_rel = slice_lo; chunk_rel < slice_hi; chunk_rel += kChunkKeys) {
          const uint32_t chunk_len = min(kChunkKeys, slice_hi - chunk_rel);
          const uint32_t num_tiles = div_ceil(chunk_len, kTileKeys);
          const uint32_t chunk_gkey0 = row_ks + chunk_rel;

          if (warp_id < kNumMathWarps) {
            math_warps(params, smem, tmem_ring, cta_scratch, taddr_math, tx, chunk_gkey0, chunk_len, num_tiles);
          } else if (warp_id == WARP_LOAD) {
            load_warp(tmap_kv, smem, kv_ring, chunk_gkey0, num_tiles);
          } else if (warp_id == WARP_MMA) {
            mma_warp(smem, kv_ring, tmem_ring, tmem_base, num_tiles);
          }
          __syncthreads();

          cta_merge_chunk_topk<uint32_t, 32, kTopK, kDeterministic>(
              smem.radix, cta_scratch, tx, warp_id, lane_id, chunk_rel, chunk_len, best_cnt);
        }
      }

      if (tx == 0) assume_global(cta_scratch)[kScratchMetaOff] = best_cnt;
      cluster_sync<kClusterSize>();

      if (cta_rank == 0) {
        cluster_merge_and_write_out<32, kTopK, kClusterSize, kDeterministic>(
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
__global__ void __cluster_dims__(Impl::kClusterSize, 1, 1) __launch_bounds__(kBlockSize, 1) fp8_fallback_kernel(
    const __grid_constant__ Fp8FallbackParams params,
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
struct Fp8FallbackKernel {
  using Impl = device::litetopk_fallback::Fp8FallbackImpl<kNumHeads, kTopK, kClusterSize, kDeterministic>;
  static constexpr auto kernel = device::litetopk_fallback::fp8_fallback_kernel<Impl>;

  static void
  run(const tvm::ffi::TensorView q_fp8,
      const tvm::ffi::TensorView weights,
      const tvm::ffi::TensorView kv_fp8,
      const tvm::ffi::TensorView kv_scale,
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

    TensorMatcher({R, kNumHeads, Impl::kHeadDim})  // q_fp8
        .with_dtype<fp8_e4m3_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(q_fp8);
    TensorMatcher({R, kNumHeads})  // weights
        .with_dtype<fp32_t>()
        .with_device(device_)
        .verify(weights);
    TensorMatcher({K, Impl::kHeadDim})  // kv_fp8
        .with_dtype<fp8_e4m3_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(kv_fp8);
    TensorMatcher({K})  // kv_scale
        .with_dtype<fp32_t>()
        .with_device(device_)
        .verify(kv_scale);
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
        q_fp8.data_ptr(),
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        {Impl::kHeadDim, kNumHeads, static_cast<uint64_t>(num_rows)},
        {Impl::kHeadDim, static_cast<uint64_t>(kNumHeads) * Impl::kHeadDim},
        {Impl::kHeadDim, kNumHeads, 1},
        {.swizzle = CU_TENSOR_MAP_SWIZZLE_128B});
    const auto tmap_kv = tma::make_map(
        kv_fp8.data_ptr(),
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        {Impl::kHeadDim, static_cast<uint64_t>(num_keys)},
        {Impl::kHeadDim},
        {Impl::kHeadDim, kTileKeys},
        {.swizzle = CU_TENSOR_MAP_SWIZZLE_128B});
    const auto params = Fp8FallbackParams{
        .weights = static_cast<const float*>(weights.data_ptr()),
        .kv_scale = static_cast<const float*>(kv_scale.data_ptr()),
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
