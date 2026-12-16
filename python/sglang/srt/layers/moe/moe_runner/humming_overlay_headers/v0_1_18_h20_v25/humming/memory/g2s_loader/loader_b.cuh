// Modified copy of humming-kernels 0.1.18 include/humming/memory/g2s_loader/loader_b.cuh (Apache-2.0).
// SGLang header overlay on humming 0.1.18; see
// sglang/srt/layers/moe/moe_runner/humming_overlay.py. Changes: load accepts kLoadK and dispatches
// to load_legacy_k<kLoadK> when loading a K-padded tail block without TMA.

#pragma once

#include <humming/utils/all.cuh>


template <class Ctx>
class G2SMemoryLoaderB {
private:
  using ProblemShape = typename Ctx::ProblemShape;
  using SharedStorage = typename Ctx::SharedStorage;
  using BlockShape = typename Ctx::BlockShape;
  using ElementA = typename Ctx::ElementA;
  using ElementQB = typename Ctx::ElementQB;

  static constexpr bool kUseWarpSpec = Ctx::kUseWarpSpec;
  static constexpr bool kUseTma = Ctx::kUseTmaB;
  static constexpr bool kUseCpAsync = Ctx::kUseCpAsync;
  static constexpr bool kUseAiu = USE_PPU && kUseCpAsync && !kUseTma;
  static constexpr uint32_t kNumLoadThreads = Ctx::kNumLoadThreads;
  static constexpr uint32_t kLoadThreadOffset = Ctx::kLoadThreadOffset;
  static constexpr uint32_t kMultiCastSizeB = Ctx::kMultiCastSizeB;
  // M-grouped traversal reuses B immediately across neighboring CTAs. Avoid
  // retaining streamed weights at the expense of A's reuse across N tiles.
  static constexpr bool kEvictWeightsFirst = (Ctx::kUseUmmaSplitLoads && Ctx::kRasterGroupM > 1) || Ctx::kEvictWeightsFirst;

  static constexpr uint32_t kWeightSmemBits = SharedStorage::kWeightSmemBits;
  static constexpr uint32_t kSwizzleBytes = MIN(128u, SharedStorage::kWeightStageK *kWeightSmemBits / 8);
  static constexpr uint32_t kSwizzleK = kSwizzleBytes * 8 / kWeightSmemBits;
  static constexpr uint32_t kPackSizeK = Ctx::kUsePackedKLayout ? 64 : (256 / ElementA::kBits);
  static constexpr uint32_t kSmemStride = BlockShape::N * kPackSizeK * ElementQB::kBits / 32 / 4;
  static constexpr uint32_t kGmemStride = ProblemShape::N * kPackSizeK * ElementQB::kBits / 32 / 4;
  static constexpr uint32_t kGmemExpertStride = ProblemShape::N * ProblemShape::K * ElementQB::kBits / 32 / 4;
  static constexpr uint32_t kNumInt4s = kSmemStride * BlockShape::K / kPackSizeK;

public:
  Ctx &ctx;
  const CUtensorMap *tensor_map_ptr;
  const int4 *gmem_ptr_raw;
  const int4 *gmem_ptr;

  uint32_t row_offset;
  uint32_t col_offset;
  uint32_t cluster_rank = blockIdx.x % kMultiCastSizeB;

  CUDA_INLINE
  G2SMemoryLoaderB(Ctx &ctx) : ctx(ctx) {
    const void *ptr = ctx.params.b;
    if constexpr (kUseTma) {
      tensor_map_ptr = reinterpret_cast<const CUtensorMap *>(ptr);
    } else {
      gmem_ptr_raw = reinterpret_cast<const int4 *>(ptr);
    }
  }

  static constexpr bool kCanHoistB_Wide = !kUseTma && !kUseAiu && !Ctx::kUseRawWeight && !Ctx::kUseFlatWeight &&
                                          (kSmemStride % kNumLoadThreads == 0);
  static constexpr bool kCanHoistB_Narrow = !kUseTma && !kUseAiu && !Ctx::kUseRawWeight && !Ctx::kUseFlatWeight &&
                                            !kCanHoistB_Wide && (kNumLoadThreads % kSmemStride == 0) && (kNumInt4s % kNumLoadThreads == 0);
  static constexpr bool kCanHoistB = kCanHoistB_Wide || kCanHoistB_Narrow;
  static constexpr uint32_t kStageInt4sB = kGmemStride * (BlockShape::K / kPackSizeK);

  template <uint32_t kStages>
  CUDA_INLINE void advance_stages() {
    if constexpr (Ctx::kUseRawWeight || Ctx::kUseFlatWeight) {
      row_offset += kStages * BlockShape::K;
      if constexpr (!kUseTma) gmem_ptr += kStages * (BlockShape::K * ElementQB::kBits / 128 * (Ctx::kUseFlatWeight ? ProblemShape::N : 1));
      return;
    }
    row_offset += kStages * (BlockShape::K / kPackSizeK);
    if constexpr (!kUseAiu) gmem_ptr += kStages * kStageInt4sB;
  }

  template <bool kShouldAdvance = true, uint32_t kLoadK = BlockShape::K, uint32_t kStageDelta = 0>
  CUDA_INLINE void load_offset(int4 *smem_ptr, void *mbar_ptr) {
    if constexpr (kCanHoistB_Wide) {
      const uint32_t tid = ctx.load_thread_id();
      constexpr uint32_t kLineIters = kSmemStride / kNumLoadThreads;
      constexpr uint32_t kLines = kLoadK / kPackSizeK;
      PRAGMA_UNROLL
      for (uint32_t i = 0; i < kLines; i++) {
        PRAGMA_UNROLL
        for (uint32_t j = 0; j < kLineIters; j++) {
          uint32_t smem_off = (i * kLineIters + j) * kNumLoadThreads + tid;
          int64_t gmem_off = int64_t(kStageDelta * kStageInt4sB + i * kGmemStride + j * kNumLoadThreads) - 64;
          {
            uint32_t smem_base_tid = cast_smem_ptr_to_uint(&ctx.smem.stages[0].b[0]) + tid * 16;
            uint32_t smem_byte_off = (cast_smem_ptr_to_uint(smem_ptr) - cast_smem_ptr_to_uint(&ctx.smem.stages[0].b[0])) + ((i * kLineIters + j) * kNumLoadThreads) * 16;
            if constexpr (kUseCpAsync && kEvictWeightsFirst && CP_ASYNC_EVICT_FIRST_SUPPORTED) {
              asm volatile("cp.async.cg.shared.global.L2::cache_hint.L2::256B [%0], [%1], 16, %2;\n"
                           :: "r"(smem_base_tid + smem_byte_off), "l"(gmem_ptr + gmem_off), "l"(create_tma_cache_policy()) : "memory");
            } else {
              legacy_load<kUseCpAsync, int4, 0, kEvictWeightsFirst>(gmem_ptr + gmem_off, smem_ptr + smem_off);
            }
          }
        }
      }
      if constexpr (kShouldAdvance) advance_stages<1>();
      return;
    } else if constexpr (kCanHoistB_Narrow) {
      const uint32_t tid = ctx.load_thread_id();
      constexpr uint32_t kTotalInt4s = kSmemStride * (kLoadK / kPackSizeK);
      constexpr uint32_t kFullIters = kTotalInt4s / kNumLoadThreads;
      constexpr uint32_t kRemInt4s = kTotalInt4s % kNumLoadThreads;
      constexpr uint32_t kDeltaPerIter = (kNumLoadThreads / kSmemStride) * kGmemStride;
      PRAGMA_UNROLL
      for (uint32_t i = 0; i < kFullIters; i++) {
        uint32_t smem_off = i * kNumLoadThreads + tid;
        uint32_t gmem_off = kStageDelta * kStageInt4sB + i * kDeltaPerIter;
        legacy_load<kUseCpAsync, int4, 0, kEvictWeightsFirst>(gmem_ptr + gmem_off, smem_ptr + smem_off);
      }
      if constexpr (kRemInt4s > 0) {
        uint32_t smem_off = kFullIters * kNumLoadThreads + tid;
        uint32_t gmem_off = kStageDelta * kStageInt4sB + kFullIters * kDeltaPerIter;
        legacy_load_pred<kUseCpAsync, int4, 0, kEvictWeightsFirst>(
            gmem_ptr + gmem_off, smem_ptr + smem_off, tid < kRemInt4s);
      }
      if constexpr (kShouldAdvance) advance_stages<1>();
      return;
    }
    load<kShouldAdvance, kLoadK>(smem_ptr, mbar_ptr);
  }

  template <bool kShouldAdvance = true, uint32_t kLoadK = BlockShape::K>
  CUDA_INLINE void load(int4 *smem_ptr, void *mbar_ptr) {
    if constexpr (Ctx::kUseFlatWeight && !kUseTma) load_flat(smem_ptr);
    else if constexpr (Ctx::kUseRawWeight && !kUseTma) load_raw(smem_ptr);
    else if constexpr (kUseAiu) load_aiu(smem_ptr);
    else if constexpr (kUseTma) load_tma(smem_ptr, mbar_ptr);
    else if constexpr (kCanHoistB) {
      load_offset<false, kLoadK, 0>(smem_ptr, mbar_ptr);
    } else if constexpr (kLoadK < BlockShape::K && kLoadK % kPackSizeK == 0)
      load_legacy_k<kLoadK>(smem_ptr);
    else load_legacy(smem_ptr);
    if constexpr (kShouldAdvance) advance();
  }

  CUDA_INLINE
  void load_aiu(int4 *smem_ptr) {
    uint32_t warp_id = ctx.load_thread_id() / 32;
    if (warp_id == 0) {
      aiu_load_gmem_linear_3d(
          gmem_ptr, smem_ptr,
          ProblemShape::K / kPackSizeK, ProblemShape::N / 32, kPackSizeK * ElementQB::kBits,
          row_offset, col_offset, 0,
          BlockShape::K / kPackSizeK, BlockShape::N / 32, kPackSizeK * ElementQB::kBits);
    }
  }

  CUDA_INLINE
  void load_tma(int4 *smem_ptr, void *mbar_ptr) {
    if (ctx.load_thread_id() == 0) {
      if constexpr (Ctx::kUseFlatWeight) {
        uint32_t expert_k = col_offset / ProblemShape::N * ProblemShape::K + row_offset;
        if (cluster_rank == 0)
          tma_load_5d<kMultiCastSizeB, kEvictWeightsFirst>(tensor_map_ptr, smem_ptr, mbar_ptr,
              0, col_offset % 64 / 16, col_offset % ProblemShape::N / 64, 0, expert_k * ElementQB::kBits / 128);
      } else if constexpr (Ctx::kUseRawWeight) {
        constexpr uint32_t kCoordinateBits = SharedStorage::kExpandUmmaWeight ? 1 : 32 / ElementQB::kBits;
        uint32_t start_k = kCoordinateBits == 1 ? row_offset / 128 * 128 : row_offset;
        PRAGMA_UNROLL
        for (uint32_t k = 0; k < SharedStorage::kWeightStageK; k += kSwizzleK) {
          PRAGMA_UNROLL
          for (uint32_t n = 0; n < SharedStorage::kWeightStageN; n += 256) {
            uint32_t offset = (k / kSwizzleK * SharedStorage::kWeightStageN + n) * kSwizzleBytes / sizeof(int4);
            if (cluster_rank == 0) tma_load_2d<kMultiCastSizeB, kEvictWeightsFirst, Ctx::kUseUmmaCooperativeTma ? 2 : 1>(
                tensor_map_ptr, smem_ptr + offset, mbar_ptr, (start_k + k) / kCoordinateBits, col_offset + n);
          }
        }
      } else if constexpr (kMultiCastSizeB == 1) {
        tma_load_3d<1, kEvictWeightsFirst, Ctx::kUseUmmaCooperativeTma ? 2 : 1>(tensor_map_ptr, smem_ptr, mbar_ptr, 0, col_offset, row_offset);
      } else if (cluster_rank == 0) {
        tma_load_3d<kMultiCastSizeB>(tensor_map_ptr, smem_ptr, mbar_ptr, 0, col_offset, row_offset);
      }
    }
  }

  CUDA_INLINE
  void prefetch_tma() {
    if constexpr (kUseTma && kMultiCastSizeB == 1) {
      if (ctx.load_thread_id() == 0) {
        if constexpr (!Ctx::kUseRawWeight && !Ctx::kUseFlatWeight) tma_prefetch_3d(tensor_map_ptr, 0, col_offset, row_offset);
      }
    }
  }

  CUDA_INLINE static uint32_t permute_wgmma_ss_row(uint32_t row) {
    constexpr uint32_t kWarpN = Ctx::WarpShape::N;
    constexpr uint32_t kGroupN = 4 * kWarpN;
    uint32_t row_in_group = row % kGroupN;
    return row / kGroupN * kGroupN +
           row_in_group % kWarpN / 16 * 64 + row_in_group / kWarpN * 16 + row_in_group % 16;
  }

  CUDA_INLINE
  void load_raw(int4 *smem_ptr) {
    if constexpr (kUseAiu) return load_raw_aiu(smem_ptr);
    static_assert(ElementA::kBits == ElementQB::kBits);
    constexpr uint32_t kRowInt4s = BlockShape::K * ElementQB::kBits / 128;
    constexpr uint32_t kGlobalRowInt4s = ProblemShape::K * ElementQB::kBits / 128;
    constexpr uint32_t kSwizzleInt4s = kSwizzleBytes / sizeof(int4);
    uint32_t smem_base = cast_smem_ptr_to_uint(smem_ptr) / 128;
    PRAGMA_UNROLL
    for (uint32_t i = 0; i < CEIL_DIV(BlockShape::N * kRowInt4s, kNumLoadThreads); ++i) {
      uint32_t index = i * kNumLoadThreads + ctx.load_thread_id();
      uint32_t row = index / kRowInt4s;
      uint32_t col = index % kRowInt4s;
      uint32_t offset = (col / kSwizzleInt4s * BlockShape::N + row) * kSwizzleInt4s + col % kSwizzleInt4s;
      uint32_t swizzled_offset = offset ^ ((smem_base + offset / 8) % kSwizzleInt4s);
      legacy_load_pred<kUseCpAsync, int4, 0, kEvictWeightsFirst>(gmem_ptr + row * kGlobalRowInt4s + col,
                                                                 smem_ptr + swizzled_offset, row < BlockShape::N);
    }
  }

  CUDA_INLINE
  void load_flat(int4 *smem_ptr) {
    constexpr uint32_t kChunkRows = MIN(64u, BlockShape::N);
    constexpr uint32_t kTileInt4s = kChunkRows * BlockShape::K * ElementQB::kBits / 128;
    PRAGMA_UNROLL
    for (uint32_t i = 0; i < CEIL_DIV(kNumInt4s, kNumLoadThreads); ++i) {
      uint32_t index = i * kNumLoadThreads + ctx.load_thread_id();
      uint32_t row = index / kTileInt4s * 64 + index % kChunkRows;
      uint32_t col = index % kTileInt4s / kChunkRows;
      if constexpr (Ctx::kUseWgmmaCpAsyncNPermute) row = permute_wgmma_ss_row(row);
      uint32_t offset = col * BlockShape::N + row;
      uint32_t gmem_offset = col * ProblemShape::N + index / kTileInt4s * 64 + index % kChunkRows;
      legacy_load_pred<kUseCpAsync, int4, 0, kEvictWeightsFirst>(gmem_ptr + gmem_offset, smem_ptr + offset, index < kNumInt4s);
    }
  }

  CUDA_INLINE
  void load_raw_aiu(int4 *smem_ptr) {
    const uint32_t warp_id = ctx.load_thread_id() / 32;
    PRAGMA_UNROLL
    for (uint32_t slab = warp_id; slab < CEIL_DIV(BlockShape::K, kSwizzleK); slab += kNumLoadThreads / 32) {
      aiu_load_gmem<ElementQB::kBits>(
          gmem_ptr_raw, smem_ptr + slab * BlockShape::N * kSwizzleBytes / sizeof(int4),
          ProblemShape::N * MAX(1u, Ctx::kNumExperts), ProblemShape::K,
          col_offset, row_offset + slab * kSwizzleK,
          BlockShape::N, kSwizzleK);
    }
  }

  CUDA_INLINE
  void load_legacy(int4 *smem_ptr) {
    legacy_load_2d<
        kUseCpAsync, kNumInt4s, kNumLoadThreads,
        kGmemStride, kSmemStride, kLoadThreadOffset, int4, kEvictWeightsFirst>(gmem_ptr, smem_ptr);
  }

  template <uint32_t kLoadK>
  CUDA_INLINE void load_legacy_k(int4 *smem_ptr) {
    constexpr uint32_t kTailInt4s = kSmemStride * (kLoadK / kPackSizeK);
    legacy_load_2d<
        kUseCpAsync, kTailInt4s, kNumLoadThreads,
        kGmemStride, kSmemStride, kLoadThreadOffset, int4, kEvictWeightsFirst>(gmem_ptr, smem_ptr);
  }

  CUDA_INLINE
  void advance() {
    if constexpr (Ctx::kUseRawWeight || Ctx::kUseFlatWeight) {
      row_offset += BlockShape::K;
      if constexpr (!kUseTma) gmem_ptr += BlockShape::K * ElementQB::kBits / 128 * (Ctx::kUseFlatWeight ? ProblemShape::N : 1);
      return;
    }
    row_offset += BlockShape::K / kPackSizeK;
    if constexpr (!kUseAiu) gmem_ptr += kGmemStride * BlockShape::K / kPackSizeK;
  }

  CUDA_INLINE
  void seek(uint32_t expert_id, uint32_t n_block_id, uint32_t k_block_id) {
    if constexpr (Ctx::kUseRawWeight || Ctx::kUseFlatWeight) {
      row_offset = k_block_id * BlockShape::K;
      col_offset = expert_id * ProblemShape::N + n_block_id * BlockShape::N;
      if constexpr (!kUseTma) {
        if constexpr (Ctx::kUseFlatWeight) {
          uint64_t expert_offset = uint64_t(expert_id) * ProblemShape::N * ProblemShape::K;
          uint64_t offset = expert_offset + uint64_t(row_offset) * ProblemShape::N;
          gmem_ptr = gmem_ptr_raw + offset * ElementQB::kBits / 128 + n_block_id * BlockShape::N;
        } else {
          uint64_t offset = uint64_t(col_offset) * ProblemShape::K + row_offset;
          gmem_ptr = gmem_ptr_raw + offset * ElementQB::kBits / 128;
        }
      }
      return;
    }
    row_offset = k_block_id * (BlockShape::K / kPackSizeK);
    if constexpr (kUseTma) row_offset += expert_id * (ProblemShape::K / kPackSizeK);
    col_offset = n_block_id * (kUseAiu ? BlockShape::N / 32 : BlockShape::N * ElementQB::kBits / 32);

    uint64_t gmem_offset = uint64_t(expert_id) * kGmemExpertStride;
    if constexpr (!kUseAiu) gmem_offset += n_block_id * kSmemStride + k_block_id * (kGmemStride * BlockShape::K / kPackSizeK);
    if constexpr (kCanHoistB_Wide) {
      gmem_offset += ctx.load_thread_id() + 64;
    } else if constexpr (kCanHoistB_Narrow) {
      uint32_t tid = ctx.load_thread_id();
      gmem_offset += tid + (kGmemStride - kSmemStride) * (tid / kSmemStride);
    }
    gmem_ptr = gmem_ptr_raw + gmem_offset;
  }
};
