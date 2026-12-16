#pragma once

#include <humming/utils/all.cuh>


template <typename scalar_t2, typename T>
CUDA_INLINE T reduce_add_f162(T &a, T &b) {
  scalar_t2 *a_half2_ptr = reinterpret_cast<scalar_t2 *>(&a);
  scalar_t2 *b_half2_ptr = reinterpret_cast<scalar_t2 *>(&b);

  PRAGMA_UNROLL
  for (uint32_t i = 0; i < sizeof(T) / 4; i++) {
    a_half2_ptr[i] = __hadd2(a_half2_ptr[i], b_half2_ptr[i]);
  };
  return a;
};


template <typename scalar_t2, typename T>
CUDA_INLINE T atomic_reduce_add_f162(T &a, T &b) {
  scalar_t2 *a_half2_ptr = reinterpret_cast<scalar_t2 *>(&a);
  scalar_t2 *b_half2_ptr = reinterpret_cast<scalar_t2 *>(&b);

  PRAGMA_UNROLL
  for (uint32_t i = 0; i < sizeof(T) / 4; i++) {
    atomicAdd(&b_half2_ptr[i], a_half2_ptr[i]);
  };
  return a;
};

template <class Ctx, class ArithClass>
class EpilogueGmemWriter : F16Conversion<typename Ctx::ElementC> {
private:
  using SharedStorage = typename Ctx::SharedStorage;
  using ProblemShape = typename Ctx::ProblemShape;
  using BlockShape = typename Ctx::BlockShape;
  using WarpShape = typename Ctx::WarpShape;
  using PadShape = typename Ctx::PadShape;
  using ElementC = typename Ctx::ElementC;

  static constexpr bool kUseStreamK = Ctx::kUseStreamK;
  static constexpr bool kUseTmaC = Ctx::kUseTmaC;

  static constexpr bool kIsIndexedGemm = Ctx::kIsIndexedGemm;
  static constexpr bool kIsGroupedGemm = Ctx::kIsGroupedGemm;

  static constexpr uint32_t kNumMathThreads = Ctx::kNumMathThreads;
  static constexpr uint32_t kOutputRows = SharedStorage::kOutputRows;
  static constexpr bool kUseTma3d = (ProblemShape::N - PadShape::N) % 64 == 0;
  uint32_t descriptor_rows = 0;

  using scalar_t = typename F16Conversion<ElementC>::scalar_t;
  using scalar_t2 = typename F16Conversion<ElementC>::scalar_t2;

public:
  // Each WGMMA warpgroup owns its M rows and four warp tiles in N.
  // Tile-wide dependencies are handled at the epilogue's entry/exit boundaries.
  static constexpr uint32_t kWarpgroupColumns = WarpShape::N * 4;
  static constexpr bool kUseWarpgroupEpilogue = SharedStorage::kUseWarpgroupOutput;
  static constexpr bool kHasNativeAtomicAdd = Ctx::kSmVersion >= 90 || !std::is_same<ElementC, BFloat16>::value;

  Ctx &ctx;
  ArithClass &arith;
  int4 *gmem_ptr_raw;
  int4 *gmem_ptr;
  const CUtensorMap *tensor_map_ptr;

  uint32_t row_offset;
  uint32_t col_offset;
  uint32_t output_shape_m;
  uint32_t block_output_shape_m;

  CUDA_INLINE
  EpilogueGmemWriter(Ctx &ctx, ArithClass &arith) : ctx(ctx), arith(arith) {
    const void *ptr = ctx.params.c;
    if constexpr (kUseTmaC) {
      tensor_map_ptr = reinterpret_cast<const CUtensorMap *>(ptr);
      if constexpr (SharedStorage::kUseDynamicOutputMap) {
        if (ctx.math_thread_id() == 0) ctx.smem.tensor_map_buffer[0] = tensor_map_ptr[0];
      }
    } else {
      gmem_ptr_raw = reinterpret_cast<int4 *>(const_cast<void *>(ptr));
    }

    output_shape_m = ctx.params.shape_m * (kIsIndexedGemm ? ctx.params.top_k : 1);
  }

  CUDA_INLINE
  void write(uint32_t slice_id, uint32_t slice_count, uint32_t first_row) {
    if constexpr (kUseWarpgroupEpilogue) {
      if (ctx.k_warp_id() != 0) return;
      if constexpr (kUseTmaC) {
        write_warpgroup_tma(slice_id, slice_count);
      } else {
        uint32_t first_column = ctx.n_warp_id() / 4 * kWarpgroupColumns;
        uint32_t first_partition_row = ctx.m_warp_offset();
        write_legacy<WarpShape::M, kWarpgroupColumns, kOutputRows, 128>(
            slice_id, slice_count, first_row + first_partition_row, first_column, first_partition_row * 8);
      }
    } else if constexpr (kUseTmaC) {
      write_tma(slice_id, slice_count);
    } else {
      write_legacy(slice_id, slice_count, first_row);
    }
  };

  CUDA_INLINE void write_warpgroup_tma(uint32_t slice_id, uint32_t slice_count) {
    bool is_leader = false;
    if (ctx.math_thread_id() % 128 < 32) is_leader = warp_elect_leader();
    if (is_leader) {
      uint32_t first_column = ctx.n_warp_id() / 4 * kWarpgroupColumns;
      uint32_t first_row = ctx.m_warp_offset();
      constexpr uint32_t kStoreColumns = kUseTma3d ? SharedStorage::kOutputTileColumns : 64;
      PRAGMA_UNROLL
      for (uint32_t column = 0; column < kWarpgroupColumns; column += kStoreColumns) {
        uint32_t smem_offset = ((first_column + column) / 64 * kOutputRows + first_row) * 8;
        uint32_t output_column = col_offset + first_column + column;
        if constexpr (kUseTma3d) {
          if (!kUseStreamK || slice_count == 1 || slice_id == 0)
            tma_store_3d(ctx.smem.reduce + smem_offset, tensor_map_ptr, 0, row_offset + first_row, output_column / 64);
          else
            tma_reduce_add_3d(ctx.smem.reduce + smem_offset, tensor_map_ptr, 0, row_offset + first_row, output_column / 64);
        } else {
          if (!kUseStreamK || slice_count == 1 || slice_id == 0)
            tma_store_2d(ctx.smem.reduce + smem_offset, tensor_map_ptr, output_column, row_offset + first_row);
          else
            tma_reduce_add_2d(ctx.smem.reduce + smem_offset, tensor_map_ptr, output_column, row_offset + first_row);
        }
      }
      tma_commit_store_group();
    }
    if constexpr (kUseStreamK) {
      if (slice_count > 1 && slice_id != slice_count - 1) tma_wait_store_group<0>();
    }
  }

  template <uint32_t kRows = kOutputRows,
      uint32_t kColumns = BlockShape::N, uint32_t kStorageRows = kRows, uint32_t kWriterThreads = kNumMathThreads>
  CUDA_INLINE void write_legacy(uint32_t slice_id, uint32_t slice_count, uint32_t first_row = 0, uint32_t first_column = 0,
      uint32_t buffer_offset = 0, uint32_t valid_rows = kRows) {
    constexpr uint32_t total_write_int4s = kRows * kColumns / 8;
    constexpr uint32_t iters = CEIL_DIV(total_write_int4s, kWriterThreads);
    uint32_t smem_base = offsetof(SharedStorage, reduce) / 128 % 8;
    uint32_t writer_thread = ctx.math_thread_id();
    if constexpr (kWriterThreads != kNumMathThreads) writer_thread %= kWriterThreads;

    if constexpr (!kUseStreamK && PadShape::N == 0 && (total_write_int4s % kWriterThreads == 0) && (kWriterThreads % (8 * kRows) == 0)) {
      uint32_t local_row = writer_thread / 8 % kRows;
      if (local_row >= valid_rows) return;
      uint32_t gmem_row = first_row + local_row;
      if constexpr (kIsIndexedGemm) gmem_row = ctx.get_wr_row_index()[gmem_row];
      if (gmem_row >= (kIsIndexedGemm ? output_shape_m : block_output_shape_m)) return;
      uint32_t smem_col = writer_thread % 8;
      constexpr uint32_t kColBlockStep = kWriterThreads / (8 * kRows);
      uint32_t col_block0 = writer_thread / (8 * kRows);
      int4 *row_base = gmem_ptr + uint64_t(gmem_row) * (ProblemShape::N / 8) + first_column / 8 + col_block0 * 8 + smem_col;
      PRAGMA_UNROLL
      for (uint32_t i = 0; i < iters; i++) {
        uint32_t column_block = col_block0 + i * kColBlockStep;
        uint32_t smem_row = (first_column / 64 + column_block) * kStorageRows + local_row;
        uint32_t swizzled_col = smem_col ^ ((smem_row + smem_base) % 8);
        int4 val = ctx.smem.reduce[buffer_offset + smem_row * 8 + swizzled_col];
        int4 *dst = row_base + i * kColBlockStep * 8;
          if constexpr (Ctx::kSmVersion >= 90 && Ctx::kIsIndexedGemm) {
            uint64_t policy;
            asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
            asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;"
                         :: "l"(dst), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w), "l"(policy) : "memory");
          } else {
            *dst = val;
          }
      }
      return;
    }
        PRAGMA_UNROLL
    for (uint32_t i = 0; i < iters; i++) {
      uint32_t index = writer_thread + kWriterThreads * i;
      if (index < total_write_int4s) {
        uint32_t local_row = index / 8 % kRows;
        if (local_row >= valid_rows) continue;
        uint32_t column_block = index / (8 * kRows);
        uint32_t smem_row = (first_column / 64 + column_block) * kStorageRows + local_row;
        uint32_t smem_col = index % 8;
        uint32_t swizzled_col = smem_col ^ ((smem_row + smem_base) % 8);
        uint32_t smem_offset = buffer_offset + smem_row * 8 + swizzled_col;
        uint32_t gmem_row = first_row + local_row;
        if constexpr (kIsIndexedGemm) gmem_row = ctx.get_wr_row_index()[gmem_row];
        uint32_t gmem_col = first_column / 8 + column_block * 8 + smem_col;
        bool valid_row = gmem_row < (kIsIndexedGemm ? output_shape_m : block_output_shape_m);
        bool valid_column = PadShape::N == 0 || col_offset + gmem_col * 8 < ProblemShape::N - PadShape::N;
        if (!valid_row || !valid_column) continue;

        int4 val = ctx.smem.reduce[smem_offset];
        uint32_t gmem_offset = gmem_row * ((ProblemShape::N - PadShape::N) / 8) + gmem_col;
        if (!kUseStreamK || slice_count == 1 || slice_id == 0) {
          gmem_ptr[gmem_offset] = val;
        } else if (kHasNativeAtomicAdd && slice_count > 3) {
          atomic_reduce_add_f162<scalar_t2>(val, gmem_ptr[gmem_offset]);
        } else {
          gmem_ptr[gmem_offset] = reduce_add_f162<scalar_t2>(val, gmem_ptr[gmem_offset]);
        }
      }
    }
  }

  template <uint32_t kColumns = BlockShape::N>
  CUDA_INLINE void write_chunk(uint32_t slice_id, uint32_t slice_count, uint32_t first_row,
      uint32_t rows, uint32_t buffer_offset, uint32_t first_column = 0) {
    constexpr uint32_t kRows = kOutputRows;
    if constexpr (kUseTmaC) {
      if constexpr (kUseTma3d) {
        if (ctx.math_thread_id() == 0) {
          uint32_t smem_offset = buffer_offset + first_column / 64 * kRows * 8;
          uint32_t column = (col_offset + first_column) / 64;
          uint32_t row = row_offset + first_row;
          if (!kUseStreamK || slice_count == 1 || slice_id == 0)
            tma_store_3d(ctx.smem.reduce + smem_offset, tensor_map_ptr, 0, row, column);
          else
            tma_reduce_add_3d(ctx.smem.reduce + smem_offset, tensor_map_ptr, 0, row, column);
          tma_commit_store_group();
        }
      } else {
        uint32_t column_block = ctx.math_thread_id();
        if (column_block < kColumns / 64) {
          uint32_t smem_offset = buffer_offset + (first_column / 64 + column_block) * kRows * 8;
          write_tma_tile(slice_id, slice_count, smem_offset,
              col_offset + first_column + column_block * 64, row_offset + first_row);
        }
      }
    } else {
      write_legacy<kRows, kColumns>(slice_id, slice_count, first_row, first_column, buffer_offset, rows);
    }
  }

  CUDA_INLINE
  void write_tma_tile(uint32_t slice_id, uint32_t slice_count, uint32_t smem_offset, uint32_t column, uint32_t row) {
    if (!kUseStreamK || slice_count == 1 || slice_id == 0)
      tma_store_2d(ctx.smem.reduce + smem_offset, tensor_map_ptr, column, row);
    else
      tma_reduce_add_2d(ctx.smem.reduce + smem_offset, tensor_map_ptr, column, row);
    tma_commit_store_group();
  }

  CUDA_INLINE
  void write_tma(uint32_t slice_id, uint32_t slice_count) {
    static_assert(!kIsIndexedGemm);
    write_chunk(slice_id, slice_count, 0, BlockShape::M, 0);
    if constexpr (kUseStreamK) {
      if (slice_count > 1 && slice_id != slice_count - 1) tma_wait_store_group<0>();
    }
  }

  CUDA_INLINE
  void seek(uint32_t m_block_id, uint32_t n_block_id, uint32_t current_shape_m, uint32_t m_offset) {
    if constexpr (kIsGroupedGemm) {
      output_shape_m = current_shape_m;
      row_offset = m_offset;
    } else {
      row_offset = m_block_id * BlockShape::M;
    }
    block_output_shape_m = row_offset < output_shape_m ? MIN(output_shape_m - row_offset, BlockShape::M) : 0;
    col_offset = n_block_id * BlockShape::N;
    if constexpr (SharedStorage::kUseDynamicOutputMap) {
      uint32_t rows = output_shape_m;
      if constexpr (BlockShape::M % kOutputRows != 0) rows = MIN(rows, row_offset + BlockShape::M);
      if (rows != descriptor_rows) {
        // Each issuing thread drains its stores before the CTA descriptor is overwritten.
        tma_wait_store_group<0>();
        ctx.sync_math_threads();
        if (ctx.math_thread_id() == 0) {
          tensor_map_replace_global_dim<1>(ctx.smem.tensor_map_buffer, rows);
          ctx.params.tensor_map_buffer[blockIdx.x] = ctx.smem.tensor_map_buffer[0];
          tensor_map_release_cta();
          tensor_map_acquire_cta(ctx.params.tensor_map_buffer + blockIdx.x);
        }
        ctx.sync_math_threads();
        descriptor_rows = rows;
      }
    }

    if constexpr (!kUseTmaC) {
      uint32_t offset = n_block_id * (BlockShape::N * 2 / 16);
      if constexpr (!kIsIndexedGemm) {
        constexpr uint32_t kShapeN = ProblemShape::N - PadShape::N;
        offset += MIN(row_offset, output_shape_m) * (kShapeN / 8);
      }
      gmem_ptr = gmem_ptr_raw + offset;
    }
  };

  CUDA_INLINE
  void update_tensor_map_ptr(const CUtensorMap *tensor_map_ptr_) {
    tensor_map_ptr = tensor_map_ptr_;
  };
};
