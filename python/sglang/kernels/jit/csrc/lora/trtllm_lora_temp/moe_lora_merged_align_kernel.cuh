/* Copyright 2025 SGLang Team. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

// LoRA merged-virtual-expert routing align, fused with the virtual-expert id
// computation. Replaces the (_fused_virtual_topk_ids triton kernel + native
// moe_align_block_size) two-launch pair on the `--lora-use-virtual-experts`
// path: the align/scatter kernels read the RAW topk_ids + token_lora_mapping
// and compute the merged virtual id inline (mirrors _fused_virtual_topk_ids),
// so virtual_topk_ids is never materialized to global memory.
//
// Shared-outer and compact EP routing support up to 1024 effective buckets,
// using fused scatter for eligible shapes and two kernels otherwise. Larger
// domains keep the old path through the Python dispatcher.

#pragma once

#include <sgl_kernel/bits.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#ifndef WARP_SIZE
#define WARP_SIZE 32
#endif

#define CEILDIV(x, y) (((x) + (y) - 1) / (y))

#define VEC_SIZE 4
namespace sglang {

using Vec = int4;

namespace moe_lora_merged {

template <bool HasAdapterEnabled>
__device__ __forceinline__ bool
adapter_is_enabled(int lora_id, const int32_t* adapter_enabled, int num_slots, int64_t enabled_stride) {
  if (lora_id < 0 || lora_id >= num_slots) return false;
  if constexpr (HasAdapterEnabled) {
    return adapter_enabled[lora_id * enabled_stride] != 0;
  }
  return true;
}

// Inline mirror of _fused_virtual_topk_ids_kernel (virtual_experts.py). Returns
// the merged virtual expert id for flat slot `i` (range [-1, virtual_num_experts);
// -1 is the dropped/masked sentinel). The caller adds +1 to get the histogram
// bucket (sentinel -> bucket 0), matching the native +1 offset convention.
template <typename scalar_t, bool HasAdapterEnabled>
__device__ __forceinline__ int compute_virtual_id(
    const scalar_t* __restrict__ topk_ids,
    const int32_t* __restrict__ token_lora_mapping,
    size_t i,
    int top_k,
    int num_experts_for_weight,
    int local_expert_offset,
    int local_num_experts,
    bool ep_local,
    bool shared_outer,
    bool compact,
    const int32_t* __restrict__ adapter_enabled,
    int num_slots,
    int64_t enabled_stride) {
  int m = static_cast<int>(i) / top_k;
  int lora_id = token_lora_mapping[m];
  bool mask_val = adapter_is_enabled<HasAdapterEnabled>(lora_id, adapter_enabled, num_slots, enabled_stride);

  scalar_t original_id = topk_ids[i];
  if (!mask_val || original_id < 0) return -1;
  if (!shared_outer && original_id >= num_experts_for_weight) return -1;
  int base = shared_outer ? 0 : static_cast<int>(original_id);
  if (ep_local) {
    bool owned = base >= local_expert_offset && base < local_expert_offset + local_num_experts;
    base = owned ? base : -1;
  }
  if (base < 0) return -1;
  // compact: dense LOCAL expert id in [0, local_num_experts) so the histogram
  // spans only local_num_experts buckets instead of the full global virtual
  // space (337/385 empty under EP). Assumes max_loras==1 (adapter shift is 0;
  // the wrapper guards). expert_ids is converted back to global at write time.
  if (compact) return base - local_expert_offset;
  return base + lora_id * num_experts_for_weight;
}

template <typename scalar_t, bool HasAdapterEnabled>
__global__ void count_and_sort_expert_tokens_kernel(
    const scalar_t* __restrict__ topk_ids,
    const int32_t* __restrict__ token_lora_mapping,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ cumsum_buffer,
    size_t numel,
    int top_k,
    int num_experts_for_weight,
    int local_expert_offset,
    int local_num_experts,
    bool ep_local,
    bool shared_outer,
    bool do_skip,
    bool compact,
    const int32_t* __restrict__ adapter_enabled,
    int num_slots,
    int64_t enabled_stride) {
  const size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = blockDim.x * gridDim.x;

  for (size_t i = tid; i < numel; i += stride) {
    int vid = compute_virtual_id<scalar_t, HasAdapterEnabled>(
        topk_ids,
        token_lora_mapping,
        i,
        top_k,
        num_experts_for_weight,
        local_expert_offset,
        local_num_experts,
        ep_local,
        shared_outer,
        compact,
        adapter_enabled,
        num_slots,
        enabled_stride);
    // EP skip: dropped/masked slots (vid < 0) produce no delta on this rank, so
    // they never need a slot in sorted_token_ids -> skip the global atomicAdd
    // (kills the sentinel-bucket-0 contention). When do_skip is off they fall
    // into bucket 0 (old behavior, kept for the bitwise-equivalence guardrail).
    if (do_skip && vid < 0) continue;
    int32_t expert_id = vid + 1;
    int32_t rank_post_pad = atomicAdd(&cumsum_buffer[expert_id], 1);
    sorted_token_ids[rank_post_pad] = i;
  }
}

template <typename scalar_t, bool HasAdapterEnabled, bool WriteInactivePrefixCount>
__global__ void moe_align_block_size_kernel(
    const scalar_t* __restrict__ topk_ids,
    const int32_t* __restrict__ token_lora_mapping,
    bool* __restrict__ token_lora_mask,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad,
    int32_t num_experts,
    int32_t block_size,
    size_t numel,
    int32_t* __restrict__ cumsum,
    bool pad_sorted_token_ids,
    const int32_t scan_size,
    int32_t max_num_tokens_padded,
    int top_k,
    int num_experts_for_weight,
    int local_expert_offset,
    int local_num_experts,
    bool ep_local,
    bool shared_outer,
    bool do_skip,
    bool compact,
    const int32_t* __restrict__ adapter_enabled,
    int num_slots,
    int64_t enabled_stride) {
  // Use a separate thread block to populate sorted_token_ids
  if (blockIdx.x == 1) {
    if (pad_sorted_token_ids) {
      Vec fill_vec;
      fill_vec.x = fill_vec.y = fill_vec.z = fill_vec.w = numel;
      // Whole vectors only; a partial last vector would write past the buffer.
      int32_t total_vecs = max_num_tokens_padded / VEC_SIZE;
      Vec* out_ptr = reinterpret_cast<Vec*>(sorted_token_ids);
      for (int32_t i = threadIdx.x; i < total_vecs; i += blockDim.x) {
        out_ptr[i] = fill_vec;
      }
      for (int32_t i = total_vecs * VEC_SIZE + threadIdx.x; i < max_num_tokens_padded; i += blockDim.x) {
        sorted_token_ids[i] = numel;
      }
    }
    return;
  }

  extern __shared__ int32_t smem[];
  int32_t* shared_counts = smem;                  // [num_experts]
  int32_t* prefix = shared_counts + num_experts;  // [num_experts + 1]
  int32_t* scan_buf = prefix + num_experts + 1;   // [scan_size]
  __shared__ int32_t s_total_tokens_post_pad;

  const size_t tid = threadIdx.x;
  const size_t stride = blockDim.x;

  if (tid < num_experts) {
    shared_counts[tid] = 0;
  }

  __syncthreads();

  for (size_t i = tid; i < numel; i += stride) {
    int vid = compute_virtual_id<scalar_t, HasAdapterEnabled>(
        topk_ids,
        token_lora_mapping,
        i,
        top_k,
        num_experts_for_weight,
        local_expert_offset,
        local_num_experts,
        ep_local,
        shared_outer,
        compact,
        adapter_enabled,
        num_slots,
        enabled_stride);
    // EP skip: dropped/masked slots don't increment any bucket (sentinel bucket
    // 0 stays empty), so they never get a block and never reach count_and_sort.
    if (!do_skip || vid >= 0) {
      atomicAdd(&shared_counts[vid + 1], 1);
    }
    // Publish the same bounded adapter predicate used by both routing passes.
    if (static_cast<int>(i) % top_k == 0) {
      int m = static_cast<int>(i) / top_k;
      token_lora_mask[m] =
          adapter_is_enabled<HasAdapterEnabled>(token_lora_mapping[m], adapter_enabled, num_slots, enabled_stride);
    }
  }

  __syncthreads();

  int32_t padded_count = 0;
  if (tid < num_experts) {
    int32_t count = shared_counts[tid];
    padded_count = (count + block_size - 1) / block_size * block_size;
    scan_buf[tid] = padded_count;
  }

  // Intra warp prefix sum
  int32_t* warp_sums = scan_buf + scan_size;  // [<= 32]
  const int warp_id = tid / WARP_SIZE;
  const int lane_id = tid & (WARP_SIZE - 1);
  const int num_warps_for_scan = (scan_size + WARP_SIZE - 1) / WARP_SIZE;
  const int warp_sum = device::warp::inclusive_sum<32>(padded_count);
  if (lane_id == WARP_SIZE - 1) warp_sums[warp_id] = warp_sum;
  __syncthreads();

  // warp0 accumulate all the block's prefix sum
  if (tid < WARP_SIZE) {
    int val = (tid < num_warps_for_scan) ? warp_sums[tid] : 0;
    int incl = device::warp::inclusive_sum<32>(val);
    warp_sums[tid] = incl;
  }
  __syncthreads();

  // Every thread obtains the whole block's sum
  if (tid == 0) {
    prefix[num_experts] = warp_sums[num_warps_for_scan - 1];
    s_total_tokens_post_pad = prefix[num_experts];
    *total_tokens_post_pad = s_total_tokens_post_pad;
    if constexpr (WriteInactivePrefixCount) {
      total_tokens_post_pad[1] = CEILDIV(shared_counts[0], block_size);
    }
  }
  __syncthreads();

  // Fill 0 to scan_buf extended area (tid >= num_expert)
  if (tid >= num_experts && tid < scan_size) scan_buf[tid] = 0;
  __syncthreads();

  // Perform 2 level exclusive-prefix-sum to scan_buf
  int v = (tid < scan_size) ? scan_buf[tid] : 0;
  int pre = device::warp::inclusive_sum<32>(v) - v;
  if (lane_id == WARP_SIZE - 1) warp_sums[warp_id] = pre + v;
  __syncthreads();

  if (warp_id == 0) {
    int val = (lane_id < num_warps_for_scan) ? warp_sums[lane_id] : 0;
    warp_sums[lane_id] = device::warp::inclusive_sum<32>(val) - val;
  }
  __syncthreads();

  int offset = warp_sums[warp_id];
  if (tid < scan_size) scan_buf[tid] = pre + offset;
  __syncthreads();

  // Write prefix[0..num_experts - 1] and cumsum
  if (tid < num_experts) prefix[tid] = scan_buf[tid];
  // Publish the prefix before other threads binary-search it below.
  __syncthreads();

  if (tid <= num_experts) {
    cumsum[tid] = prefix[tid];
  }
  // fill expert_ids
  const int32_t num_blocks = s_total_tokens_post_pad / block_size;
  for (int32_t i = tid; i < num_blocks; i += stride) {
    int32_t block_start = i * block_size;
    int left = 0, right = num_experts;
    while (left < right) {
      int mid = (left + right) >> 1;
      if (prefix[mid] <= block_start) {
        left = mid + 1;
      } else {
        right = mid;
      }
    }
    // Restore global IDs only for real compact buckets. The negative bucket
    // stays -1 so overwrite consumers can zero it before touching weights.
    expert_ids[i] = left == 1 ? -1 : left - 2 + (compact ? local_expert_offset : 0);
  }
}

// Single-block fused variant: does fill + histogram + scan + expert_ids + scatter
// in ONE threadblock (one launch), eliminating the separate count_and_sort kernel
// AND its redundant re-computation of the virtual id (cached in shared `svids`).
// Only valid for small numel (the scatter is single-block); the wrapper routes
// large numel (prefill) to the 2-kernel path. do_skip omits dropped slots;
// overwrite consumers can retain them for the existing negative-expert store.
template <typename scalar_t, bool HasAdapterEnabled, bool WriteInactivePrefixCount>
__global__ void fused_align_scatter_kernel(
    const scalar_t* __restrict__ topk_ids,
    const int32_t* __restrict__ token_lora_mapping,
    bool* __restrict__ token_lora_mask,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad,
    int32_t num_experts,
    int32_t block_size,
    size_t numel,
    int32_t* __restrict__ cumsum,
    const int32_t scan_size,
    int32_t max_num_tokens_padded,
    int top_k,
    int num_experts_for_weight,
    int local_expert_offset,
    int local_num_experts,
    bool ep_local,
    bool shared_outer,
    bool do_skip,
    bool compact,
    const int32_t* __restrict__ adapter_enabled,
    int num_slots,
    int64_t enabled_stride) {
  extern __shared__ int32_t smem[];
  int32_t* shared_counts = smem;                  // [num_experts]
  int32_t* prefix = shared_counts + num_experts;  // [num_experts + 1]
  int32_t* scan_buf = prefix + num_experts + 1;   // [scan_size]
  int32_t* warp_sums = scan_buf + scan_size;      // [WARP_SIZE]
  int32_t* cursor = warp_sums + WARP_SIZE;        // [num_experts] scatter cursor
  int32_t* svids = cursor + num_experts;          // [numel] cached virtual ids
  __shared__ int32_t s_total_tokens_post_pad;

  const size_t tid = threadIdx.x;
  const size_t stride = blockDim.x;
  const int warp_id = tid / WARP_SIZE;
  const int lane_id = tid & (WARP_SIZE - 1);
  const int num_warps_for_scan = (scan_size + WARP_SIZE - 1) / WARP_SIZE;

  // Phase 1: fill sorted_token_ids with the `numel` padding sentinel.
  {
    Vec fill_vec;
    fill_vec.x = fill_vec.y = fill_vec.z = fill_vec.w = numel;
    // Whole vectors only; a partial last vector would write past the buffer.
    int32_t total_vecs = max_num_tokens_padded / VEC_SIZE;
    Vec* out_ptr = reinterpret_cast<Vec*>(sorted_token_ids);
    for (int32_t i = threadIdx.x; i < total_vecs; i += blockDim.x) {
      out_ptr[i] = fill_vec;
    }
    for (int32_t i = total_vecs * VEC_SIZE + threadIdx.x; i < max_num_tokens_padded; i += blockDim.x) {
      sorted_token_ids[i] = numel;
    }
  }
  if (tid < num_experts) shared_counts[tid] = 0;
  __syncthreads();

  // Phase 2: histogram + cache the virtual id per slot + token_lora_mask.
  for (size_t i = tid; i < numel; i += stride) {
    int vid = compute_virtual_id<scalar_t, HasAdapterEnabled>(
        topk_ids,
        token_lora_mapping,
        i,
        top_k,
        num_experts_for_weight,
        local_expert_offset,
        local_num_experts,
        ep_local,
        shared_outer,
        compact,
        adapter_enabled,
        num_slots,
        enabled_stride);
    svids[i] = vid;
    if (!do_skip || vid >= 0) {
      atomicAdd(&shared_counts[vid + 1], 1);
    }
    if (static_cast<int>(i) % top_k == 0) {
      int m = static_cast<int>(i) / top_k;
      token_lora_mask[m] =
          adapter_is_enabled<HasAdapterEnabled>(token_lora_mapping[m], adapter_enabled, num_slots, enabled_stride);
    }
  }
  __syncthreads();

  // Phase 3: padded counts + two-level warp exclusive prefix sum (verbatim).
  int32_t padded_count = 0;
  if (tid < num_experts) {
    int32_t count = shared_counts[tid];
    padded_count = (count + block_size - 1) / block_size * block_size;
    scan_buf[tid] = padded_count;
  }
  const int warp_sum = device::warp::inclusive_sum<32>(padded_count);
  if (lane_id == WARP_SIZE - 1) warp_sums[warp_id] = warp_sum;
  __syncthreads();
  if (tid < WARP_SIZE) {
    int val = (tid < num_warps_for_scan) ? warp_sums[tid] : 0;
    int incl = device::warp::inclusive_sum<32>(val);
    warp_sums[tid] = incl;
  }
  __syncthreads();
  if (tid == 0) {
    prefix[num_experts] = warp_sums[num_warps_for_scan - 1];
    s_total_tokens_post_pad = prefix[num_experts];
    *total_tokens_post_pad = s_total_tokens_post_pad;
    if constexpr (WriteInactivePrefixCount) {
      total_tokens_post_pad[1] = CEILDIV(shared_counts[0], block_size);
    }
  }
  __syncthreads();
  if (tid >= num_experts && tid < scan_size) scan_buf[tid] = 0;
  __syncthreads();
  int v = (tid < scan_size) ? scan_buf[tid] : 0;
  int pre = device::warp::inclusive_sum<32>(v) - v;
  if (lane_id == WARP_SIZE - 1) warp_sums[warp_id] = pre + v;
  __syncthreads();
  if (warp_id == 0) {
    int val = (lane_id < num_warps_for_scan) ? warp_sums[lane_id] : 0;
    warp_sums[lane_id] = device::warp::inclusive_sum<32>(val) - val;
  }
  __syncthreads();
  int off = warp_sums[warp_id];
  if (tid < scan_size) scan_buf[tid] = pre + off;
  __syncthreads();
  if (tid < num_experts) prefix[tid] = scan_buf[tid];
  if (tid <= num_experts) cumsum[tid] = prefix[tid];
  __syncthreads();

  // Phase 4: expert_ids (binary search per block) + init the scatter cursor.
  const int32_t num_blocks = s_total_tokens_post_pad / block_size;
  for (int32_t i = tid; i < num_blocks; i += stride) {
    int32_t block_start = i * block_size;
    int left = 0, right = num_experts;
    while (left < right) {
      int mid = (left + right) >> 1;
      if (prefix[mid] <= block_start) {
        left = mid + 1;
      } else {
        right = mid;
      }
    }
    expert_ids[i] = left == 1 ? -1 : left - 2 + (compact ? local_expert_offset : 0);
  }
  if (tid < num_experts) cursor[tid] = prefix[tid];
  __syncthreads();

  // Phase 5: scatter owned tokens using the cached virtual ids + shared cursor.
  for (size_t i = tid; i < numel; i += stride) {
    int vid = svids[i];
    if (do_skip && vid < 0) continue;
    int bucket = vid + 1;
    int pos = atomicAdd(&cursor[bucket], 1);
    sorted_token_ids[pos] = i;
  }
}

}  // namespace moe_lora_merged

template <typename scalar_t, bool HasAdapterEnabled, bool WriteInactivePrefixCount>
struct MoeLoraMergedAlignKernel {
  static void
  run(tvm::ffi::TensorView topk_ids,
      tvm::ffi::TensorView token_lora_mapping,
      tvm::ffi::TensorView token_lora_mask,
      int32_t num_experts,
      int32_t block_size,
      tvm::ffi::TensorView sorted_token_ids,
      tvm::ffi::TensorView expert_ids,
      tvm::ffi::TensorView num_tokens_post_pad,
      tvm::ffi::TensorView cumsum_buffer,
      int32_t num_experts_for_weight,
      int32_t local_expert_offset,
      int32_t local_num_experts,
      bool ep_local,
      bool shared_outer,
      bool do_skip,
      bool compact,
      bool fuse_scatter,
      tvm::ffi::Optional<tvm::ffi::TensorView> adapter_enabled,
      int32_t num_slots) {
    using namespace host;

    auto num_tokens_sym = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();

    TensorMatcher({num_tokens_sym, -1}).with_dtype<scalar_t>().with_device(device).verify(topk_ids);
    TensorMatcher({num_tokens_sym}).with_dtype<int32_t>().with_device(device).verify(token_lora_mapping);
    TensorMatcher({num_tokens_sym}).with_dtype(DLDataType{kDLBool, 8, 1}).with_device(device).verify(token_lora_mask);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).ensure_alignment(16).verify(sorted_token_ids);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(expert_ids);
    if constexpr (WriteInactivePrefixCount) {
      TensorMatcher({2}).with_dtype<int32_t>().with_device(device).ensure_alignment(8).verify(num_tokens_post_pad);
    } else {
      TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(num_tokens_post_pad);
    }
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(cumsum_buffer);

    constexpr int32_t kThreads = 1024;
    constexpr int32_t kMaxBuckets = 1024;

    const auto top_k = topk_ids.size(1);
    const auto numel = topk_ids.numel();
    CHECK_HOST(top_k > 0);
    CHECK_HOST(block_size > 0) << block_size;
    // num_experts is the bucket count (virtual_num_experts + 1, or local_num_experts + 1 when compact).
    CHECK_HOST(num_experts > 0 && num_experts <= kMaxBuckets) << num_experts;
    CHECK_HOST(num_experts_for_weight > 0) << num_experts_for_weight;
    CHECK_HOST(num_slots >= 0) << num_slots;
    CHECK_HOST(!ep_local || (local_expert_offset >= 0 && local_num_experts >= 0))
        << local_expert_offset << ' ' << local_num_experts;
    if (compact) {
      CHECK_HOST(ep_local && !shared_outer && num_slots <= 1);
      CHECK_HOST(local_num_experts < num_experts) << local_num_experts << ' ' << num_experts;
    } else {
      const auto required_buckets = static_cast<int64_t>(num_slots) * num_experts_for_weight + 1;
      CHECK_HOST(required_buckets <= num_experts) << required_buckets << ' ' << num_experts;
    }

    const int32_t* enabled_ptr = nullptr;
    int64_t enabled_stride = 0;
    if constexpr (HasAdapterEnabled) {
      CHECK_HOST(adapter_enabled.has_value());
      const auto enabled_view = adapter_enabled.value();
      TensorMatcher({num_slots}).with_strides({-1}).with_dtype<int32_t>().with_device(device).verify(enabled_view);
      enabled_stride = enabled_view.stride(0);
      enabled_ptr = static_cast<const int32_t*>(enabled_view.data_ptr());
    } else {
      CHECK_HOST(!adapter_enabled.has_value());
    }

    const auto active_buckets = std::min<int64_t>(numel, do_skip ? num_experts - 1 : num_experts);
    const auto min_m_blocks = active_buckets == 0 ? 0 : (numel - active_buckets) / block_size + active_buckets;
    const auto min_tokens_padded = min_m_blocks * block_size;
    const auto max_num_tokens_padded = sorted_token_ids.size(0);
    CHECK_HOST(max_num_tokens_padded >= min_tokens_padded) << max_num_tokens_padded << ' ' << min_tokens_padded;
    CHECK_HOST(expert_ids.size(0) >= min_m_blocks) << expert_ids.size(0) << ' ' << min_m_blocks;
    CHECK_HOST(cumsum_buffer.size(0) >= num_experts + 1) << cumsum_buffer.size(0) << ' ' << num_experts;

    const auto dl_device = device.unwrap();
    const auto* topk_ids_ptr = static_cast<const scalar_t*>(topk_ids.data_ptr());
    const auto* tlm_ptr = static_cast<const int32_t*>(token_lora_mapping.data_ptr());
    auto* token_lora_mask_ptr = static_cast<bool*>(token_lora_mask.data_ptr());
    auto* sorted_token_ids_ptr = static_cast<int32_t*>(sorted_token_ids.data_ptr());
    auto* expert_ids_ptr = static_cast<int32_t*>(expert_ids.data_ptr());
    auto* num_tokens_post_pad_ptr = static_cast<int32_t*>(num_tokens_post_pad.data_ptr());
    auto* cumsum_buffer_ptr = static_cast<int32_t*>(cumsum_buffer.data_ptr());

    const auto scan_size = static_cast<int32_t>(host::round_up_pow2(static_cast<uint32_t>(num_experts)));

    if (fuse_scatter) {
      constexpr auto fused =
          moe_lora_merged::fused_align_scatter_kernel<scalar_t, HasAdapterEnabled, WriteInactivePrefixCount>;
      // Extra shared memory for the scatter cursor [num_experts] and cached virtual ids [numel].
      // The Python wrapper caps fused_shmem at 47 KiB (within the 48 KiB default smem limit).
      const auto shmem = (numel + num_experts * 3 + 1 + scan_size + WARP_SIZE) * sizeof(int32_t);
      LaunchKernel(dim3(1), dim3(kThreads), dl_device, shmem)(
          fused,
          topk_ids_ptr,
          tlm_ptr,
          token_lora_mask_ptr,
          sorted_token_ids_ptr,
          expert_ids_ptr,
          num_tokens_post_pad_ptr,
          num_experts,
          block_size,
          static_cast<std::size_t>(numel),
          cumsum_buffer_ptr,
          scan_size,
          static_cast<int32_t>(max_num_tokens_padded),
          static_cast<int>(top_k),
          num_experts_for_weight,
          local_expert_offset,
          local_num_experts,
          ep_local,
          shared_outer,
          do_skip,
          compact,
          enabled_ptr,
          num_slots,
          enabled_stride);
      return;
    }

    const auto shared_mem_size = (num_experts * 2 + 1 + scan_size + WARP_SIZE) * sizeof(int32_t);

    constexpr auto align_kernel =
        moe_lora_merged::moe_align_block_size_kernel<scalar_t, HasAdapterEnabled, WriteInactivePrefixCount>;
    LaunchKernel(dim3(2), dim3(kThreads), dl_device, shared_mem_size)(
        align_kernel,
        topk_ids_ptr,
        tlm_ptr,
        token_lora_mask_ptr,
        sorted_token_ids_ptr,
        expert_ids_ptr,
        num_tokens_post_pad_ptr,
        num_experts,
        block_size,
        static_cast<std::size_t>(numel),
        cumsum_buffer_ptr,
        true,
        scan_size,
        static_cast<int32_t>(max_num_tokens_padded),
        static_cast<int>(top_k),
        num_experts_for_weight,
        local_expert_offset,
        local_num_experts,
        ep_local,
        shared_outer,
        do_skip,
        compact,
        enabled_ptr,
        num_slots,
        enabled_stride);

    if (numel == 0) return;

    constexpr int32_t kSortThreads = 256;
    constexpr int64_t kMaxBlocks = 65535;
    const auto actual_blocks = static_cast<uint32_t>(std::min(host::div_ceil(numel, kSortThreads), kMaxBlocks));

    constexpr auto sort_kernel = moe_lora_merged::count_and_sort_expert_tokens_kernel<scalar_t, HasAdapterEnabled>;
    LaunchKernel(dim3(actual_blocks), dim3(kSortThreads), dl_device)(
        sort_kernel,
        topk_ids_ptr,
        tlm_ptr,
        sorted_token_ids_ptr,
        cumsum_buffer_ptr,
        static_cast<std::size_t>(numel),
        static_cast<int>(top_k),
        num_experts_for_weight,
        local_expert_offset,
        local_num_experts,
        ep_local,
        shared_outer,
        do_skip,
        compact,
        enabled_ptr,
        num_slots,
        enabled_stride);
  }
};

}  // namespace sglang
