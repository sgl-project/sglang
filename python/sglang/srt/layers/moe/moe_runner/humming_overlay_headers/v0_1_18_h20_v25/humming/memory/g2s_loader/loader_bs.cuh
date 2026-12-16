// Modified copy of humming-kernels 0.1.18 include/humming/memory/g2s_loader/loader_bs.cuh (Apache-2.0).
// SGLang header overlay on humming 0.1.18; see
// sglang/srt/layers/moe/moe_runner/humming_overlay.py. Changes: load accepts kLoadK and dispatches
// to load_legacy_k<kLoadK> when loading a K-padded tail block without TMA.

#pragma once

#include <humming/utils/all.cuh>


template <class Ctx>
class G2SMemoryLoaderBS {
private:
  using MmaOpClass = typename Ctx::MmaOpClass;
  using ProblemShape = typename Ctx::ProblemShape;
  using BlockShape = typename Ctx::BlockShape;
  using ElementBS = typename Ctx::ElementBS;

  static constexpr bool kUseBlockScaledMma = Ctx::kUseBlockScaledMma;
  static constexpr bool kUseWarpSpec = Ctx::kUseWarpSpec;
  static constexpr bool kUseTma = Ctx::kUseTmaBS;
  static constexpr bool kEvictWeightsFirst = Ctx::kUseUmmaSplitLoads && Ctx::kRasterGroupM > 1;
  static constexpr bool kUseCpAsync = Ctx::kUseCpAsync;
  static constexpr uint32_t kNumLoadThreads = Ctx::kNumLoadThreads;
  static constexpr uint32_t kLoadThreadOffset = Ctx::kLoadThreadOffset;

  static constexpr bool kIsChannel = Ctx::kIsChannelWeightScale;
  static constexpr bool kIsGroup = Ctx::kIsGroupWeightScale;
  static constexpr bool kIsBlock = Ctx::kIsBlockWeightScale;
  static constexpr bool kIsGroupOrBlock = kIsGroup || kIsBlock;
  static constexpr bool kUseMxScale = kUseBlockScaledMma && kIsGroupOrBlock;
  static constexpr uint32_t kGroupSize = Ctx::kWeightScaleGroupSize > 0 ? Ctx::kWeightScaleGroupSize : ProblemShape::K;
  static constexpr uint32_t kGroupSizeN = kIsBlock ? Ctx::kWeightScaleGroupSizeN : 1;

  static constexpr uint32_t kSmemStride = CEIL_DIV(BlockShape::N, kGroupSizeN) * ElementBS::kBits / 32 / 4;
  static constexpr uint32_t kGmemStride = ProblemShape::N * ElementBS::kBits / 32 / 4;
  static constexpr uint32_t kProblemNumGroups = CEIL_DIV(ProblemShape::K, kGroupSize);
  static constexpr uint32_t kGmemExpertStride = kGmemStride * kProblemNumGroups;
  static constexpr uint32_t kNumGroups = CEIL_DIV(BlockShape::K, kGroupSize);
  static constexpr uint32_t kNumInt4s = kSmemStride * kNumGroups;
  static constexpr uint32_t kLoadsPerGroup = kIsChannel ? 1 : CEIL_DIV(kGroupSize, BlockShape::K);

  static constexpr uint32_t kPartMmaShapeK = 256 / MmaOpClass::kATypeBits;
  static constexpr uint32_t kMxScaleVec = kPartMmaShapeK / kGroupSize;
  static constexpr bool kUseUmmaScale = Ctx::kUseUmma && kUseMxScale;
  static constexpr uint32_t kUmmaScaleN = MAX(BlockShape::N, 128);
  static constexpr uint32_t kMxTmaWidth = kUseUmmaScale ? kUmmaScaleN : BlockShape::N / (kMxScaleVec == 1 ? 2 : 1);
  static constexpr uint32_t kMxSmemStride = kUseUmmaScale ? kUmmaScaleN / 4 : BlockShape::N / (kMxScaleVec == 1 ? 8 : 4);
  static constexpr uint32_t kMxGmemStride = kUseUmmaScale ? CEIL_DIV(ProblemShape::N, 128) * 32 : ProblemShape::N / (kMxScaleVec == 1 ? 8 : 4);
  static constexpr uint32_t kMxGmemExpertStride = kMxGmemStride * kProblemNumGroups / (kMxScaleVec == 1 ? 2 : 4);
  static constexpr uint32_t kMxNumInt4s = kUseUmmaScale ? kMxSmemStride * CEIL_DIV(kNumGroups, 4) : kMxSmemStride * kNumGroups / (kMxScaleVec == 1 ? 2 : 4);

public:
  Ctx &ctx;
  const CUtensorMap *tensor_map_ptr;
  const int4 *gmem_ptr_raw;
  const int4 *gmem_ptr;

  uint32_t row_offset = 0;
  uint32_t col_offset;
  uint32_t counter = 0;
  uint32_t scale_group_offset = 0;

  CUDA_INLINE
  G2SMemoryLoaderBS(Ctx &ctx) : ctx(ctx) {
    const void *ptr = ctx.params.bs;
    if constexpr (kUseTma) {
      tensor_map_ptr = reinterpret_cast<const CUtensorMap *>(ptr);
    } else {
      gmem_ptr_raw = reinterpret_cast<const int4 *>(ptr);
    }
  }

  static constexpr bool kCanHoistBS = !kUseTma && !kIsBlock && !kUseMxScale && kIsGroup && (kLoadsPerGroup == 1) && (kNumInt4s <= kNumLoadThreads);
  static constexpr uint32_t kStageInt4sBS = kGmemStride * kNumGroups;

  template <uint32_t kStages>
  CUDA_INLINE void advance_stages() {
    if constexpr (kCanHoistBS) {
      row_offset += kStages * kNumGroups;
      gmem_ptr += kStages * kStageInt4sBS;
    } else {
      PRAGMA_UNROLL
      for (uint32_t s = 0; s < kStages; s++) advance();
    }
  }

  template <bool kShouldAdvance = true, uint32_t kCtaGroupSize = 1, uint32_t kLoadK = BlockShape::K, uint32_t kStageDelta = 0>
  CUDA_INLINE void load_offset(int4 *smem_ptr, void *mbar_ptr) {
    if constexpr (kCanHoistBS) {
      const uint32_t tid = ctx.load_thread_id();
      constexpr uint32_t kTailInt4s = kSmemStride * (kLoadK / kGroupSize);
      legacy_load_pred<kUseCpAsync, int4, 0, Ctx::kEvictWeightsFirst>(
          gmem_ptr + kStageDelta * kStageInt4sBS, smem_ptr + tid, tid < kTailInt4s);
      if constexpr (kShouldAdvance) advance_stages<1>();
      return;
    }
    load<kShouldAdvance, kCtaGroupSize, kLoadK>(smem_ptr, mbar_ptr);
  }

  template <bool kShouldAdvance = true, uint32_t kCtaGroupSize = 1, uint32_t kLoadK = BlockShape::K>
  CUDA_INLINE void load(int4 *smem_ptr, void *mbar_ptr) {
    counter = kLoadsPerGroup != 1 ? (counter + 1) % kLoadsPerGroup : 0;
    if constexpr (kUseTma) load_tma<kCtaGroupSize>(smem_ptr, mbar_ptr);
    else if constexpr (kCanHoistBS) {
      load_offset<false, kCtaGroupSize, kLoadK, 0>(smem_ptr, mbar_ptr);
    } else if constexpr (kLoadK < BlockShape::K && !kIsBlock && !kUseMxScale && (kLoadK % kGroupSize == 0))
      load_legacy_k<kLoadK>(smem_ptr);
    else load_legacy(smem_ptr);
    if constexpr (kShouldAdvance) advance();
  };

  template <uint32_t kCtaGroupSize = 1>
  CUDA_INLINE void load_tma(int4 *smem_ptr, void *mbar_ptr) {
    if (ctx.load_thread_id() == 0) {
      if constexpr (!kUseMxScale) tma_load_3d<1, kEvictWeightsFirst, kCtaGroupSize>(tensor_map_ptr, smem_ptr, mbar_ptr, 0, col_offset, row_offset);
      else if constexpr (kMxTmaWidth > 256) tma_load_3d<1, false, kCtaGroupSize>(tensor_map_ptr, smem_ptr, mbar_ptr, 0, col_offset / 256, row_offset);
      else tma_load_2d<1, false, kCtaGroupSize>(tensor_map_ptr, smem_ptr, mbar_ptr, col_offset, row_offset);
    }
  }

  CUDA_INLINE
  void prefetch_tma() {
    if constexpr (kUseTma) {
      if (ctx.load_thread_id() == 0) {
        if constexpr (!kUseMxScale) tma_prefetch_3d(tensor_map_ptr, 0, col_offset, row_offset);
        else if constexpr (kMxTmaWidth > 256) tma_prefetch_3d(tensor_map_ptr, 0, col_offset / 256, row_offset);
        else tma_prefetch_2d(tensor_map_ptr, col_offset, row_offset);
      }
    }
  }

  CUDA_INLINE
  void load_legacy(int4 *smem_ptr) {
    if constexpr (kIsBlock) {
      constexpr uint32_t kLoadStride = ProblemShape::N / kGroupSizeN;
      constexpr uint32_t kNW = CEIL_DIV(BlockShape::N, kGroupSizeN);
      constexpr uint32_t kNumScales = CEIL_DIV(BlockShape::K, kGroupSize) * kNW;
      static_assert(kNumScales <= kNumLoadThreads);
      const uint32_t thread_id = ctx.load_thread_id();
      if (thread_id < kNumScales) {
        const uint32_t *gmem_ptr_load = reinterpret_cast<const uint32_t *>(gmem_ptr_raw);
        uint32_t *smem_ptr_load = reinterpret_cast<uint32_t *>(smem_ptr);
        uint32_t gmem_row = row_offset + thread_id / kNW;
        uint32_t gmem_col = col_offset + thread_id % kNW;
        legacy_load<Ctx::kUseCpAsync>(&gmem_ptr_load[gmem_row * kLoadStride + gmem_col], &smem_ptr_load[thread_id]);
      }
    } else if constexpr (kUseMxScale) {
      legacy_load_2d<
          kUseCpAsync, kMxNumInt4s, kNumLoadThreads,
          kMxGmemStride, kMxSmemStride, kLoadThreadOffset>(gmem_ptr, smem_ptr);
    } else {
      legacy_load_2d<
          kUseCpAsync, kNumInt4s, kNumLoadThreads,
          kGmemStride, kSmemStride, kLoadThreadOffset>(gmem_ptr, smem_ptr);
    }
  }

  template <uint32_t kLoadK>
  CUDA_INLINE void load_legacy_k(int4 *smem_ptr) {
    constexpr uint32_t kTailInt4s = kSmemStride * (kLoadK / kGroupSize);
    legacy_load_2d<
        kUseCpAsync, kTailInt4s, kNumLoadThreads,
        kGmemStride, kSmemStride, kLoadThreadOffset>(gmem_ptr, smem_ptr);
  }

  CUDA_INLINE
  void advance() {
    if constexpr (kUseUmmaScale) {
      scale_group_offset += kNumGroups;
      uint32_t next_row = scale_group_offset / 4;
      gmem_ptr += (next_row - row_offset) * kMxGmemStride;
      row_offset = next_row;
    } else if constexpr (kUseMxScale) {
      row_offset += kNumGroups / (kMxScaleVec == 1 ? 2 : 4);
      gmem_ptr += kMxGmemStride * kNumGroups / (kMxScaleVec == 1 ? 2 : 4);
    } else if (kIsGroupOrBlock && (kLoadsPerGroup == 1 || counter == 0)) {
      row_offset += kNumGroups;
      gmem_ptr += kGmemStride * kNumGroups;
    }
  }

  CUDA_INLINE
  void seek(uint32_t expert_id, uint32_t n_block_id, uint32_t k_block_id) {
    if constexpr (kUseUmmaScale) {
      scale_group_offset = CEIL_DIV(kProblemNumGroups, 4) * 4 * expert_id + k_block_id * kNumGroups;
      row_offset = scale_group_offset / 4;
      col_offset = n_block_id * BlockShape::N / 128 * 128;
      gmem_ptr = gmem_ptr_raw + row_offset * kMxGmemStride + col_offset / 4;
      return;
    }
    if constexpr (kUseMxScale) {
      row_offset = kProblemNumGroups / (kMxScaleVec == 1 ? 2 : 4) * expert_id;
    } else {
      row_offset = kProblemNumGroups * expert_id;
    }

    if constexpr (kIsGroupOrBlock) {
      if constexpr (kUseMxScale) {
        row_offset += k_block_id * (kNumGroups / (kMxScaleVec == 1 ? 2 : 4));
      } else if constexpr (BlockShape::K >= kGroupSize) {
        row_offset += k_block_id * kNumGroups;
      } else {
        row_offset += (k_block_id * BlockShape::K) / kGroupSize;
      }
    }

    if constexpr (kUseMxScale) {
      col_offset = n_block_id * (BlockShape::N / (kMxScaleVec == 1 ? 2 : 1));
    } else if constexpr (kIsBlock) {
      col_offset = (n_block_id * BlockShape::N) / kGroupSizeN;
    } else {
      col_offset = n_block_id * (BlockShape::N / 16);
    }

    uint32_t gmem_offset;
    if constexpr (kUseMxScale) {
      gmem_offset = row_offset * kMxGmemStride + n_block_id * kMxSmemStride;
    } else {
      gmem_offset = row_offset * kGmemStride + n_block_id * kSmemStride;
      if constexpr (kCanHoistBS) {
        uint32_t tid = ctx.load_thread_id();
        gmem_offset += tid + (kGmemStride - kSmemStride) * (tid / kSmemStride);
      }
    }
    gmem_ptr = gmem_ptr_raw + gmem_offset;
  }
};
