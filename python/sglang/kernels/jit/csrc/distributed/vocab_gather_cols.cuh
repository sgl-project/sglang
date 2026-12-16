// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// Column-placed NVLink all-gather of a TP vocab shard (SGLANG_OPT_LOGITS_NVLINK_GATHER_COLS).
//
// Each rank holds `in` = [rows, w] (its vocab columns). Every rank multicast-stores its rows straight into the
// columns [rank * w, (rank + 1) * w) of a symmetric-memory output [rows, world * w], so the gathered logits come out
// in their final row-major layout. The NCCL ring path gathers rank-stacked [world, rows, w] and then needs a strided
// [world, rows, w] -> [rows, world * w] copy (torch's non-vectorized elementwise kernel), which on VR at the c56
// verify rows (64-160 fp32 rows of 32768 columns) costs as much as the gather itself.
//
// Protocol (that of NVLinkComm's pull all-gather, only the destination index differs): CTA b of every rank meets CTA
// b of every peer at a multicast barrier before its first store (every peer is inside this kernel, so whatever read
// the previous gather's output on that peer has finished, in stream order), stores, then meets them again with
// release/acquire semantics (every multicast store of every peer has landed before this grid exits). The grid must
// be the same on every rank.
#pragma once

#include <sgl_kernel/ffi.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <sgl_kernel/distributed/communicator.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/extra/stl.h>
#include <tvm/ffi/object.h>

#include <algorithm>
#include <bit>
#include <cstdint>

namespace sglang {

struct VocabGatherColsParams {
  const void* __restrict__ input;  // [rows, w], contiguous
  uint8_t* output_mc;              // multicast VA of the [rows, world * w] output
  device::distributed::Semaphore* sem_local;
  device::distributed::Semaphore* sem_mc;
  uint32_t num_chunks;         // rows * chunks_per_row
  uint32_t chunks_per_row;     // (w / vec) / (unroll * 32)
  uint32_t out_vecs_per_row;   // world * w / vec
  uint32_t col_vec0;           // rank * w / vec
  uint32_t world_size;
};

inline constexpr uint32_t kVocabGatherColsCTASize = 512;

template <typename T, bool kUsePDL, uint32_t kUnroll>
__global__ __launch_bounds__(kVocabGatherColsCTASize, 1) void vocab_gather_cols_kernel(
    const __grid_constant__ VocabGatherColsParams p) {
  using namespace device;
  constexpr uint32_t kVecSize = 16 / sizeof(T);
  using vec_t = device::AlignedVector<packed_t<T>, kVecSize / 2>;
  constexpr uint32_t kChunkVecs = kUnroll * kWarpThreads;

  // Chunks round-robin over warps, block-fastest (neighbouring chunks on different CTAs), as the pull kernel.
  const auto warp_in_block = threadIdx.x / kWarpThreads;
  const auto global_warp_id = blockIdx.x + gridDim.x * warp_in_block;
  const auto lane_id = threadIdx.x % kWarpThreads;
  const auto num_warps = gridDim.x * (kVocabGatherColsCTASize / kWarpThreads);

  PDLWaitPrimary<kUsePDL>();
  const auto barrier = distributed::McBarrier{p.sem_local, p.sem_mc, p.world_size};
  barrier.arrive_relaxed();
  __syncthreads();

  for (auto chunk = global_warp_id; chunk < p.num_chunks; chunk += num_warps) {
    const auto row = chunk / p.chunks_per_row;
    const auto col_chunk = chunk - row * p.chunks_per_row;
    const auto src = static_cast<int64_t>(chunk) * kChunkVecs + lane_id;
    const auto dst = static_cast<int64_t>(row) * p.out_vecs_per_row + p.col_vec0 +
                     static_cast<int64_t>(col_chunk) * kChunkVecs + lane_id;
    vec_t vecs[kUnroll];
#pragma unroll
    for (uint32_t i = 0; i < kUnroll; ++i) {
      ptx::ld_global_16B(vecs[i], p.input, src + i * kWarpThreads);
    }
#pragma unroll
    for (uint32_t i = 0; i < kUnroll; ++i) {
      ptx::st_multimem_16B(vecs[i], p.output_mc, dst + i * kWarpThreads);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  barrier.arrive_rel_acq();
}

template <typename T, bool kUsePDL>
struct VocabGatherCols {
  using TensorView = tvm::ffi::TensorView;
  using CommunicatorRef = host::distributed::CommunicatorRef;
  static constexpr uint32_t kVecBytes = 16;
  static constexpr uint32_t kVecSize = kVecBytes / sizeof(T);

  template <uint32_t kUnroll>
  static void run(CommunicatorRef comm, TensorView in, int64_t out_mc_ptr, uint32_t num_blocks) {
    launch<kUnroll>(comm, in, out_mc_ptr, num_blocks, /*shard_width=*/0, /*part_col0=*/0);
  }

  // SGLANG_OPT_LOGITS_LM_HEAD_GATHER_PIPELINE: `in` = [rows, w] is the part of this rank's shard that starts at
  // column `part_col0` of a `shard_width`-wide shard; it goes to the columns [rank * shard_width + part_col0, ... + w)
  // of the [rows, world * shard_width] output (one launch a part, in stream order on every rank).
  template <uint32_t kUnroll>
  static void run_part(
      CommunicatorRef comm,
      TensorView in,
      int64_t out_mc_ptr,
      uint32_t num_blocks,
      int64_t shard_width,
      int64_t part_col0) {
    using namespace host;
    CHECK_HOST(shard_width > 0 && part_col0 >= 0) << "bad shard width " << shard_width << " / part offset " << part_col0;
    launch<kUnroll>(comm, in, out_mc_ptr, num_blocks, shard_width, part_col0);
  }

  template <uint32_t kUnroll>
  static void launch(
      CommunicatorRef comm,
      TensorView in,
      int64_t out_mc_ptr,
      uint32_t num_blocks,
      int64_t shard_width,
      int64_t part_col0) {
    using namespace host;
    constexpr uint32_t kChunkVecs = kUnroll * device::kWarpThreads;
    const auto& pull = comm->get_pull_obj();
    CHECK_HOST(pull.mc_semaphore != nullptr) << "the column gather needs the pull plane's multicast semaphores";
    CHECK_HOST(out_mc_ptr != 0) << "the column gather needs the output's multicast VA";
    auto R = SymbolicSize{"rows"};
    auto W = SymbolicSize{"local_width"};
    auto device_ = SymbolicDevice{};
    auto dtype_ = SymbolicDType{};
    dtype_.set_options<T>();
    device_.set_options<kDLGPU>();
    TensorMatcher({R, W})  //
        .with_dtype(dtype_)
        .with_device(device_)
        .verify(in);
    const auto rows = static_cast<uint32_t>(R.unwrap());
    const auto width = static_cast<uint32_t>(W.unwrap());
    CHECK_HOST(width % kVecSize == 0) << "local width " << width << " is not a whole number of 16-byte vectors";
    const auto vecs_per_row = width / kVecSize;
    CHECK_HOST(vecs_per_row % kChunkVecs == 0)
        << "local width " << width << " is not a multiple of the " << kChunkVecs * kVecSize << "-element chunk";
    const auto chunks_per_row = vecs_per_row / kChunkVecs;
    const auto world_size = pull.world_size;
    // A whole shard (shard_width 0) or a part of one at part_col0.
    const auto shard = shard_width > 0 ? static_cast<uint32_t>(shard_width) : width;
    CHECK_HOST(shard % kVecSize == 0 && part_col0 % kVecSize == 0 && part_col0 + width <= shard)
        << "part [" << part_col0 << ", " << part_col0 + width << ") does not fit a " << shard << "-column shard";
    const auto shard_vecs = shard / kVecSize;
    const auto params = VocabGatherColsParams{
        .input = in.data_ptr(),
        .output_mc = std::bit_cast<uint8_t*>(out_mc_ptr),
        .sem_local = pull.semaphores[pull.rank],
        .sem_mc = pull.mc_semaphore,
        .num_chunks = rows * chunks_per_row,
        .chunks_per_row = chunks_per_row,
        .out_vecs_per_row = world_size * shard_vecs,
        .col_vec0 = pull.rank * shard_vecs + static_cast<uint32_t>(part_col0) / kVecSize,
        .world_size = world_size,
    };
    // The grid must be identical on every rank (CTA b meets CTA b of every peer): it depends only on the hint
    // and the plane's capacity, never on this rank's data.
    const auto blocks = std::max(1u, std::min(num_blocks, pull.capacity));
    LaunchKernel(blocks, kVocabGatherColsCTASize, device_.unwrap())
        .enable_pdl(kUsePDL)(vocab_gather_cols_kernel<T, kUsePDL, kUnroll>, params);
  }
};

}  // namespace sglang
