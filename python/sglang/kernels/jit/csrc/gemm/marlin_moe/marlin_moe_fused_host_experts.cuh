// SPDX-License-Identifier: Apache-2.0
// Paged experts in the Marlin MoE kernel. A module built with SGL_MARLIN_MOE_HOST_COPY reads experts that are not
// on the GPU from host memory and copies them into GPU slots alongside computation. This file holds the parts
// that do not depend on the kernel's internals: the extra inputs, the order in which slices are computed, and the
// number of thread blocks for a single token. In a module built without the macro, the kernel's arguments are
// unchanged and the code under kReadsHostExperts is not compiled.
#pragma once

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/scalar_type.hpp>

#include <cstdint>

namespace sglang {

namespace device::marlin_moe {

// Extra arguments when experts may be stored in host memory.
struct PagedExpertInfo {
  int64_t B_host_delta = 0;                           // host weight table - B, in int4 units
  int64_t scales_host_delta = 0;                      // host scale table - scales_ptr, in int4 units
  const uint16_t* scale2_host = nullptr;              // host global scale table (NVFP4)
  const int32_t* expert_slot_ptr = nullptr;           // expert -> the slot it is paged into
  int host_ids_start = 0;                             // number of slots; ids from here on are on host
  const int32_t* missing_expert_count_ptr = nullptr;  // [1] experts this launch reads from the host
};

#ifdef SGL_MARLIN_MOE_HOST_COPY
inline constexpr bool kReadsHostExperts = true;
#define MARLIN_PAGED_EXPERT_PARAMS                                                             \
  , int64_t B_host_delta, int64_t scales_host_delta, const uint16_t *__restrict__ scale2_host, \
      const int32_t *__restrict__ expert_slot_ptr, int host_ids_start,                         \
      const int32_t *__restrict__ missing_expert_count_ptr
#define MARLIN_PAGED_EXPERT_ARGS                                                                                 \
  , paged.B_host_delta, paged.scales_host_delta, paged.scale2_host, paged.expert_slot_ptr, paged.host_ids_start, \
      paged.missing_expert_count_ptr
#define MARLIN_PAGED_EXPERT_INFO                                                                            \
  PagedExpertInfo {                                                                                         \
    B_host_delta, scales_host_delta, scale2_host, expert_slot_ptr, host_ids_start, missing_expert_count_ptr \
  }
// The launch function's extra parameters.
#define MARLIN_MM_PAGED_EXPERT_PARAMS , const PagedExpertInfo &paged, bool single_token
// The host tables as offsets from the slot tables in 16-byte units, and device addresses of the other inputs
// (see PagedExpertInfo).
#define MARLIN_FFI_PAGED_EXPERT_PARAMS                                                                                 \
  , int64_t b_host_delta, int64_t scales_host_delta, int64_t scale2_host, int64_t expert_slot, int64_t host_ids_start, \
      int64_t missing_expert_count
#define MARLIN_FFI_PAGED_EXPERT_ARGS                               \
  ,                                                                \
      device::marlin_moe::PagedExpertInfo{                         \
          b_host_delta,                                            \
          scales_host_delta,                                       \
          reinterpret_cast<const uint16_t*>(scale2_host),          \
          reinterpret_cast<const int32_t*>(expert_slot),           \
          static_cast<int>(host_ids_start),                        \
          reinterpret_cast<const int32_t*>(missing_expert_count)}, \
      topk_weights.dim() == 2 && topk_weights.size(0) == 1  // Use special tiling when the input is just one token
#else
inline constexpr bool kReadsHostExperts = false;
#define MARLIN_PAGED_EXPERT_PARAMS
#define MARLIN_PAGED_EXPERT_ARGS
#define MARLIN_PAGED_EXPERT_INFO \
  PagedExpertInfo {}
#define MARLIN_MM_PAGED_EXPERT_PARAMS
#define MARLIN_FFI_PAGED_EXPERT_PARAMS
#define MARLIN_FFI_PAGED_EXPERT_ARGS
#endif

// Whether a kernel with this weight type can read experts from host memory. Supported weight types are
// NVFP4 and MXFP4 (kFE2M1f), symmetric 4-bit integer (kU4B8) and symmetric 8-bit integer (kU8B128), each with
// group-wise scales (group_blocks > 0). Per-column scales (group_blocks == -1) and act_order (group_blocks == 0)
// are not supported.
constexpr bool can_read_host_experts(host::ScalarType w_type, int group_blocks) {
  return (w_type == host::kFE2M1f || w_type == host::kU4B8 || w_type == host::kU8B128) && group_blocks > 0;
}

// We pseudo-randomly scatter the slices that read host experts (host expert slices) among the slices for
// resident experts (resident expert slices). A slice is one group's column slice, as in the kernel, and a group is
// up to moe_block_size tokens routed to one expert (8 to 64, chosen per launch; 8 for decode-sized batches). The
// order of slices that the stripes are cut from is divided into equal intervals, one for each host expert slice.
// This slice goes at a pseudo-random position in its interval; the resident expert slices keep their
// sorted order around it.
// The names are the kernel's: slice_col_par is a slice's position in the order of slices, and slice_col and par_id
// are the slice's column and group.
struct HostExpertSliceOrder {
  const int n_tiles;                                                    // the number of column slices of a group
  const int parallel;                                                   // the number of groups
  int num_host_expert_groups = 0;                                       // 0: keep the sorted order
  int interval = 0;                                                     // the interval the thread block is in
  int interval_end = 0;                                                 // the position where the next interval starts
  int host_expert_slice_position = 0;                                   // where the interval's host expert slice goes
  int next_resident_expert_column = 0, next_resident_expert_group = 0;  // the next resident expert slice
  bool on_host_expert_slice = false;                                    // the current slice is a host expert slice

  __device__ void find_host_expert_slice_position(int s) {
    const int64_t first = (static_cast<int64_t>(s) * parallel + num_host_expert_groups - 1) / num_host_expert_groups;
    const int64_t end = (static_cast<int64_t>(s + 1) * parallel + num_host_expert_groups - 1) / num_host_expert_groups;
    uint32_t h = static_cast<uint32_t>(s) * 2654435761u;
    h ^= h >> 15;
    interval = s;
    interval_end = end;
    host_expert_slice_position = first + h % (end - first);
  }

  __device__ void first_slice(int num_host_experts, int slice_col_par, int& slice_col, int& par_id) {
    if (num_host_experts > 0 && slice_col_par < n_tiles * parallel) {
      num_host_expert_groups = min(num_host_experts, parallel);
      find_host_expert_slice_position(static_cast<int64_t>(slice_col_par) * num_host_expert_groups / parallel);
      on_host_expert_slice = slice_col_par == host_expert_slice_position;
      // The resident expert slices before this position.
      const int res = slice_col_par - interval - (slice_col_par > host_expert_slice_position);
      const int column = on_host_expert_slice ? (parallel - num_host_expert_groups) * n_tiles + interval : res;
      slice_col = column % n_tiles;
      par_id = column / n_tiles;
      next_resident_expert_column = (res + !on_host_expert_slice) % n_tiles;
      next_resident_expert_group = (res + !on_host_expert_slice) / n_tiles;
    }
  }

  // Calculate this thread block's next slice, and whether it reads from the host. Returns whether the slice
  // belongs to another group than the previous slice.
  __device__ bool next_slice(bool first_init, int slice_col_par, int& slice_col, int& par_id) {
    bool new_group = false;
    if (num_host_expert_groups > 0) {
      if (!first_init) {
        if (slice_col_par == interval_end) find_host_expert_slice_position(interval + 1);
        on_host_expert_slice = slice_col_par == host_expert_slice_position;
        int next_par;
        if (on_host_expert_slice) {
          slice_col = interval % n_tiles;
          next_par = parallel - num_host_expert_groups + interval / n_tiles;
        } else {
          slice_col = next_resident_expert_column;
          next_par = next_resident_expert_group;
          if (++next_resident_expert_column == n_tiles) {
            next_resident_expert_column = 0;
            next_resident_expert_group++;
          }
        }
        new_group = next_par != par_id;
        par_id = next_par;
      }
    } else if (slice_col == n_tiles) {
      slice_col = 0;
      par_id++;
      new_group = true;
    }
    return new_group;
  }
};

// To reduce global memory writes, round up the number of tiles given to each thread block so that it cleanly
// divides the number of tiles per column slice (at most 16).
inline int single_token_thread_blocks(int blocks, int rows, int columns, int column_tiles) {
  const int tiles = column_tiles * columns * rows;
  for (int per_block = div_ceil(tiles, blocks); per_block <= 16 && per_block <= column_tiles; per_block++) {
    if (column_tiles % per_block == 0) return tiles / per_block;
  }
  return blocks;
}

}  // namespace device::marlin_moe

}  // namespace sglang
