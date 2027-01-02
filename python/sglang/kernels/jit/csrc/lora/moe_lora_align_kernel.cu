// Temporarily adapted from https://github.com/vllm-project/vllm/blob/main/csrc/moe/moe_align_sum_kernels.cu, will
// optimize in future refactor

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#ifndef USE_ROCM
#include <cub/cub.cuh>
#else
#include <hipcub/hipcub.hpp>
#endif
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <type_traits>

#ifdef USE_ROCM
// The JIT build does not run hipify, so this file maps the CUDA spellings it
// uses onto HIP itself. Deliberately local rather than in utils.cuh: that
// header sits in nearly every kernel's dependency closure, which the build
// cache is keyed on, so editing it rebuilds every JIT module.
namespace cub = hipcub;
#define cudaDevAttrMaxSharedMemoryPerBlockOptin hipDeviceAttributeSharedMemPerBlockOptin
#define cudaFuncSetAttribute hipFuncSetAttribute
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#endif

#ifndef WARP_SIZE
#define WARP_SIZE 32
#endif

#define CEILDIV(x, y) (((x) + (y) - 1) / (y))

namespace sglang {

namespace moe {

constexpr int kBucketSortThreads = 256;
constexpr uint32_t kBucketSortSmemMax = 8192;
constexpr uint32_t kBucketBitmapMinCount = 256;
static_assert(kBucketSortThreads == 256, "bitmap_sort_range assumes 16x16 threads");

template <typename scalar_t>
SGL_DEVICE int32_t resolve_lora_expert(scalar_t raw, int32_t num_experts, const int32_t* expert_map, bool has_map) {
  int32_t expert_id;
  if constexpr (std::is_signed_v<scalar_t>) {
    const int64_t val = static_cast<int64_t>(raw);
    if (val < 0 || val >= static_cast<int64_t>(num_experts)) return -1;
    expert_id = static_cast<int32_t>(val);
  } else {
    const uint64_t val = static_cast<uint64_t>(raw);
    if (val >= static_cast<uint64_t>(num_experts)) return -1;
    expert_id = static_cast<int32_t>(val);
  }
  if (has_map) {
    expert_id = expert_map[expert_id];
    if (expert_id < 0 || expert_id >= num_experts) return -1;
  }
  return expert_id;
}

SGL_DEVICE void batcher_sort_range(int32_t* data, uint32_t n) {
  const uint32_t tid = threadIdx.x;
  for (uint32_t p = 1; p < n; p <<= 1) {
    const uint32_t p2 = p << 1;
    const uint32_t p2_mask = p2 - 1;
    for (uint32_t k = p; k >= 1; k >>= 1) {
      for (uint32_t i = tid; i + k < n; i += blockDim.x) {
        const uint32_t pos = i & p2_mask;
        const bool do_cmp = (k == p) ? (pos < p) : (pos >= k && pos + k < p2 && (((pos - k) & k) == 0));
        if (do_cmp) {
          const int32_t a = data[i];
          const int32_t b = data[i + k];
          if (a > b) {
            data[i] = b;
            data[i + k] = a;
          }
        }
      }
      __syncthreads();
    }
  }
}

SGL_DEVICE void bitmap_sort_range(int32_t* bucket_ptr, uint32_t count, uint32_t* s_bits, uint32_t num_words) {
  __shared__ int32_t s_scan[16 * 17];
  __shared__ int32_t s_group[16];
  __shared__ int32_t s_chunk_total;
  const uint32_t tid = threadIdx.x;
  const uint32_t scan_slot = (tid >> 4) * 17u + (tid & 15u);

  for (uint32_t w = tid; w < num_words; w += kBucketSortThreads) {
    s_bits[w] = 0u;
  }
  __syncthreads();

  for (uint32_t i = tid; i < count; i += kBucketSortThreads) {
    const uint32_t val = static_cast<uint32_t>(bucket_ptr[i]);
    atomicOr(&s_bits[val >> 5], 1u << (val & 31u));
  }
  __syncthreads();

  int32_t out_base = 0;
  for (uint32_t base = 0; base < num_words; base += kBucketSortThreads) {
    const uint32_t w = base + tid;
    uint32_t bits = w < num_words ? s_bits[w] : 0u;
    s_scan[scan_slot] = __popc(bits);
    __syncthreads();

    if (tid < 16u) {
      int32_t sum = 0;
      const uint32_t start = tid * 17u;
#pragma unroll
      for (uint32_t j = 0; j < 16u; ++j) {
        const int32_t c = s_scan[start + j];
        s_scan[start + j] = sum;
        sum += c;
      }
      s_group[tid] = sum;
    }
    __syncthreads();

    if (tid == 0u) {
      int32_t total = 0;
#pragma unroll
      for (uint32_t g = 0; g < 16u; ++g) {
        const int32_t c = s_group[g];
        s_group[g] = total;
        total += c;
      }
      s_chunk_total = total;
    }
    __syncthreads();

    int32_t dst = out_base + s_group[tid >> 4] + s_scan[scan_slot];
    out_base += s_chunk_total;
    __syncthreads();

    const uint32_t word_base = w << 5;
    while (bits != 0u) {
      const uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(bits)) - 1);
      bucket_ptr[dst++] = static_cast<int32_t>(word_base | bit);
      bits &= bits - 1u;
    }
    if (static_cast<uint32_t>(out_base) >= count) break;
  }
}

template <typename scalar_t>
SGL_DEVICE void _moe_align_block_size(
    const scalar_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad,
    int32_t* __restrict__ expert_map,
    int32_t num_experts,
    int32_t padded_num_experts,
    int32_t experts_per_warp,
    int32_t block_size,
    size_t numel,
    int32_t* __restrict__ cumsum,
    int32_t max_num_tokens_padded,
    int32_t max_num_m_blocks,
    int32_t model_offset,
    int32_t inactive_expert_id,
    int32_t topk_num,
    int32_t* token_mask,
    bool has_expert_map) {
  extern __shared__ int32_t shared_counts[];

  // Compute input buffer offsets. Typically these will all be 0, except when
  // using Multi LoRA.
  int sorted_token_ids_offset = max_num_tokens_padded * model_offset;
  int expert_ids_offset = max_num_m_blocks * model_offset;
  int cumsum_offset = (num_experts + 1) * model_offset;

  // Use separate threadblocks to fill sorted_token_ids.
  // This is safe since the current kernel does not use sorted_token_ids.
  if (blockIdx.x % 2) {
    // Initialize sorted_token_ids with numel
    for (size_t it = threadIdx.x; it < max_num_tokens_padded; it += blockDim.x) {
      sorted_token_ids[sorted_token_ids_offset + it] = static_cast<int32_t>(numel);
    }
    return;
  }

  const int warp_id = threadIdx.x / WARP_SIZE;
  const int my_expert_start = warp_id * experts_per_warp;

  for (int i = 0; i < experts_per_warp; ++i) {
    if (my_expert_start + i < padded_num_experts) {
      shared_counts[warp_id * experts_per_warp + i] = 0;
    }
  }

  __syncthreads();

  const size_t tid = threadIdx.x;
  const size_t stride = blockDim.x;

  for (size_t i = tid; i < numel; i += stride) {
    const int32_t expert_id = resolve_lora_expert(topk_ids[i], num_experts, expert_map, has_expert_map);
    if (expert_id < 0) continue;
    int warp_idx = expert_id / experts_per_warp;
    int expert_offset = expert_id % experts_per_warp;
    int mask = token_mask == nullptr ? 1 : token_mask[i / topk_num];
    atomicAdd(&shared_counts[warp_idx * experts_per_warp + expert_offset], mask);
  }

  __syncthreads();

  // Compute prefix sum over token counts per expert
  using BlockScan = cub::BlockScan<int32_t, 1024>;
  __shared__ typename BlockScan::TempStorage temp_storage;

  int expert_count = 0;
  int expert_id = threadIdx.x;
  if (expert_id < num_experts) {
    int warp_idx = expert_id / experts_per_warp;
    int expert_offset = expert_id % experts_per_warp;
    expert_count = shared_counts[warp_idx * experts_per_warp + expert_offset];
    expert_count = CEILDIV(expert_count, block_size) * block_size;
  }

  int cumsum_val;
  BlockScan(temp_storage).ExclusiveSum(expert_count, cumsum_val);
  if (expert_id <= num_experts) {
    cumsum[cumsum_offset + expert_id] = cumsum_val;
  }

  if (expert_id == num_experts) {
    total_tokens_post_pad[model_offset] = cumsum_val;
  }

  __syncthreads();

  if (threadIdx.x < num_experts) {
    for (int i = cumsum[cumsum_offset + threadIdx.x]; i < cumsum[cumsum_offset + threadIdx.x + 1]; i += block_size) {
      expert_ids[expert_ids_offset + i / block_size] = threadIdx.x;
    }
  }

  // Fill remaining expert_ids with 0
  const size_t fill_start_idx = cumsum[cumsum_offset + num_experts] / block_size + threadIdx.x;
  for (size_t i = fill_start_idx; i < max_num_m_blocks; i += blockDim.x) {
    expert_ids[expert_ids_offset + i] = inactive_expert_id;
  }
}

template <typename scalar_t, int32_t fill_threads>
SGL_DEVICE void _moe_align_block_size_small_batch_expert(
    const scalar_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad,
    int32_t* __restrict__ expert_map,
    int32_t num_experts,
    int32_t block_size,
    size_t numel,
    int32_t max_num_tokens_padded,
    int32_t max_num_m_blocks,
    int32_t inactive_expert_id,
    int32_t model_offset,
    int32_t topk_num,
    int32_t* token_mask,
    bool has_expert_map) {
  // Compute input buffer offsets. Typically these will all be 0, except when
  // using Multi LoRA.
  int sorted_token_ids_offset = max_num_tokens_padded * model_offset;
  int expert_ids_offset = max_num_m_blocks * model_offset;

  // Use an additional group of threads to fill sorted_token_ids.
  // Since the current kernel will use sorted_token_ids afterward,
  // we fill sorted_token_ids within the same threadblock to make
  // synchronization easier.
  if (threadIdx.x < fill_threads) {
    // Initialize sorted_token_ids with numel
    for (size_t it = threadIdx.x; it < max_num_tokens_padded; it += fill_threads) {
      sorted_token_ids[sorted_token_ids_offset + it] = static_cast<int32_t>(numel);
    }
    // Three __syncthreads() corresponding to the other threads
    __syncthreads();
    __syncthreads();
    __syncthreads();
    return;
  }

  const size_t tid = threadIdx.x - fill_threads;
  const size_t stride = blockDim.x - fill_threads;

  extern __shared__ int32_t shared_mem[];
  int32_t* cumsum = shared_mem;
  int32_t* tokens_cnts = (int32_t*)(shared_mem + num_experts + 1);

  for (int i = 0; i < num_experts; ++i) {
    tokens_cnts[(tid + 1) * num_experts + i] = 0;
  }

  const size_t tokens_per_thread = CEILDIV(numel, stride);
  const size_t start_idx = tid * tokens_per_thread;
  const size_t end_idx = min(start_idx + tokens_per_thread, numel);

  for (size_t i = start_idx; i < end_idx; ++i) {
    const int32_t expert_id = resolve_lora_expert(topk_ids[i], num_experts, expert_map, has_expert_map);
    if (expert_id < 0) continue;
    int mask = token_mask == nullptr ? 1 : token_mask[i / topk_num];
    tokens_cnts[(tid + 1) * num_experts + expert_id] += mask;
  }

  __syncthreads();

  if (tid < num_experts) {
    tokens_cnts[tid] = 0;
    for (int i = 1; i <= stride; ++i) {
      tokens_cnts[i * num_experts + tid] += tokens_cnts[(i - 1) * num_experts + tid];
    }
  }

  __syncthreads();

  if (tid == 0) {
    cumsum[0] = 0;
    for (int i = 1; i <= num_experts; ++i) {
      cumsum[i] = cumsum[i - 1] + CEILDIV(tokens_cnts[stride * num_experts + i - 1], block_size) * block_size;
    }
    total_tokens_post_pad[model_offset] = static_cast<int32_t>(cumsum[num_experts]);
  }

  __syncthreads();

  if (tid < num_experts) {
    for (int i = cumsum[tid]; i < cumsum[tid + 1]; i += block_size) {
      expert_ids[expert_ids_offset + i / block_size] = tid;
    }
  }

  // Fill remaining expert_ids with 0
  const size_t fill_start_idx = cumsum[num_experts] / block_size + tid;
  for (size_t i = fill_start_idx; i < max_num_m_blocks; i += stride) {
    expert_ids[expert_ids_offset + i] = inactive_expert_id;
  }

  for (size_t i = start_idx; i < end_idx; ++i) {
    const int32_t expert_id = resolve_lora_expert(topk_ids[i], num_experts, expert_map, has_expert_map);
    if (expert_id < 0) continue;
    int32_t rank_post_pad = tokens_cnts[tid * num_experts + expert_id] + cumsum[expert_id];

    if (token_mask == nullptr || token_mask[i / topk_num]) {
      sorted_token_ids[sorted_token_ids_offset + rank_post_pad] = static_cast<int32_t>(i);
      ++tokens_cnts[tid * num_experts + expert_id];
    }
  }
}

template <typename scalar_t>
SGL_DEVICE void _count_and_sort_expert_tokens(
    const scalar_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ cumsum_buffer,
    int32_t* __restrict__ expert_map,
    size_t numel,
    int32_t num_experts,
    int32_t max_num_tokens_padded,
    int32_t* __restrict__ token_mask,
    int32_t model_offset,
    int32_t topk_num,
    bool has_expert_map) {
  const size_t tid = blockIdx.y * blockDim.x + threadIdx.x;
  const size_t stride = blockDim.x * gridDim.y;
  const size_t cumsum_offset = static_cast<size_t>(model_offset) * (static_cast<size_t>(num_experts) + 1);
  const size_t sorted_offset = static_cast<size_t>(max_num_tokens_padded) * static_cast<size_t>(model_offset);
  const bool use_u32_div = numel <= UINT32_MAX;

  for (size_t i = tid; i < numel; i += stride) {
    const size_t token_idx = use_u32_div
                                 ? static_cast<size_t>(static_cast<uint32_t>(i) / static_cast<uint32_t>(topk_num))
                                 : (i / static_cast<size_t>(topk_num));
    if (token_mask != nullptr && !token_mask[token_idx]) {
      continue;
    }
    const int32_t expert_id = resolve_lora_expert(topk_ids[i], num_experts, expert_map, has_expert_map);
    if (expert_id < 0) continue;

    int32_t rank_post_pad = atomicAdd(&cumsum_buffer[cumsum_offset + expert_id], 1);
    sorted_token_ids[sorted_offset + rank_post_pad] = static_cast<int32_t>(i);
  }
}

template <typename scalar_t>
__global__ void moe_lora_align_block_size_kernel(
    scalar_t* __restrict__ topk_ids,
    int32_t* __restrict__ seg_indptr,
    int32_t* __restrict__ req_to_lora,
    int num_reqs,
    int64_t block_size,
    int32_t* __restrict__ expert_map,
    int num_experts,
    int max_loras,
    size_t numel,
    int max_num_tokens_padded,
    int max_num_m_blocks,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t topk_num,
    int32_t* total_tokens_post_pad,
    int32_t* adapter_enabled,
    int32_t* __restrict__ cumsum,
    int32_t experts_per_warp,
    int32_t padded_num_experts,
    int32_t* lora_ids,
    int32_t* __restrict__ token_mask,
    bool has_expert_map) {
  int lora_idx = blockIdx.x / 2;
  int lora_id = lora_ids[lora_idx];
  if (lora_id == -1 || adapter_enabled[lora_id] == 0) {
    return;
  }

  int num_tokens = numel / topk_num;
  int lora_offset = lora_id * num_tokens;

  if (blockIdx.x % 2 == 0) {
    // 1. Parallel Clear (Reset mask to 0)
    for (int i = threadIdx.x; i < num_tokens; i += blockDim.x) {
      token_mask[lora_offset + i] = 0;
    }

    if (threadIdx.x == 0) {
      total_tokens_post_pad[lora_id] = 0;
    }

    __syncthreads();

    // 2. Segment-based Fill
    for (int r = 0; r < num_reqs; ++r) {
      if (req_to_lora[r] == lora_id) {
        int start = seg_indptr[r];
        int end = seg_indptr[r + 1];
        for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
          token_mask[lora_offset + i] = 1;
        }
      }
    }

    __syncthreads();
  }

  _moe_align_block_size(
      topk_ids,
      sorted_token_ids,
      expert_ids,
      total_tokens_post_pad,
      expert_map,
      num_experts,
      padded_num_experts,
      experts_per_warp,
      block_size,
      numel,
      cumsum,
      max_num_tokens_padded,
      max_num_m_blocks,
      lora_id,
      -1,  // inactive_expert_id padding
      topk_num,
      &token_mask[(lora_id * num_tokens)],
      has_expert_map);
}

template <typename scalar_t>
__global__ void lora_count_and_sort_expert_tokens_kernel(
    const scalar_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ cumsum_buffer,
    int32_t* __restrict__ expert_map,
    size_t numel,
    int32_t num_experts,
    int32_t max_num_tokens_padded,
    int32_t topk_num,
    int32_t* token_mask,
    int32_t* lora_ids,
    int32_t* adapter_enabled,
    bool has_expert_map) {
  int lora_idx = blockIdx.x;
  int lora_id = lora_ids[lora_idx];
  if (lora_id == -1 || adapter_enabled[lora_id] == 0) {
    return;
  }

  int num_tokens = numel / topk_num;

  _count_and_sort_expert_tokens(
      topk_ids,
      sorted_token_ids,
      cumsum_buffer,
      expert_map,
      numel,
      num_experts,
      max_num_tokens_padded,
      &token_mask[(lora_id * num_tokens)],
      lora_id,
      topk_num,
      has_expert_map);
}

__global__ __launch_bounds__(kBucketSortThreads) void lora_sort_expert_buckets_kernel(
    int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ cumsum_buffer,
    int32_t num_experts,
    int32_t block_size,
    int32_t max_num_tokens_padded,
    int32_t max_num_m_blocks,
    const int32_t* __restrict__ lora_ids,
    const int32_t* __restrict__ adapter_enabled,
    uint32_t num_words,
    uint32_t smem_capacity) {
  const int lora_idx = blockIdx.y;
  const int lora_id = lora_ids[lora_idx];
  if (lora_id == -1 || adapter_enabled[lora_id] == 0) {
    return;
  }

  __shared__ int32_t s_start;
  __shared__ int32_t s_count;
  const int32_t tid = threadIdx.x;
  const size_t expert_ids_offset = static_cast<size_t>(max_num_m_blocks) * static_cast<size_t>(lora_id);
  const size_t cumsum_offset = static_cast<size_t>(lora_id) * (static_cast<size_t>(num_experts) + 1);
  const size_t sorted_offset = static_cast<size_t>(max_num_tokens_padded) * static_cast<size_t>(lora_id);

  if (tid == 0) {
    const int32_t bucket = blockIdx.x;
    const int32_t total_blocks = cumsum_buffer[cumsum_offset + num_experts] / block_size;
    int32_t lo = 0;
    int32_t hi = total_blocks;
    while (lo < hi) {
      const int32_t mid = lo + ((hi - lo) >> 1);
      if (expert_ids[expert_ids_offset + mid] < bucket) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    if (lo < total_blocks && expert_ids[expert_ids_offset + lo] == bucket) {
      const int32_t start = lo * block_size;
      const int32_t end = cumsum_buffer[cumsum_offset + bucket];
      s_start = start;
      s_count = end > start ? (end - start) : 0;
    } else {
      s_start = 0;
      s_count = 0;
    }
  }
  __syncthreads();

  const uint32_t count = static_cast<uint32_t>(s_count);
  if (count <= 1) return;

  extern __shared__ int32_t s_data[];
  int32_t* bucket_ptr = sorted_token_ids + sorted_offset + s_start;
  if (count > kBucketBitmapMinCount && num_words <= smem_capacity) {
    bitmap_sort_range(bucket_ptr, count, reinterpret_cast<uint32_t*>(s_data), num_words);
  } else if (count <= smem_capacity) {
    for (uint32_t i = tid; i < count; i += blockDim.x) {
      s_data[i] = bucket_ptr[i];
    }
    __syncthreads();
    batcher_sort_range(s_data, count);
    for (uint32_t i = tid; i < count; i += blockDim.x) {
      bucket_ptr[i] = s_data[i];
    }
  } else {
    batcher_sort_range(bucket_ptr, count);
  }
}

template <typename scalar_t, int32_t fill_threads>
__global__ void moe_lora_align_block_size_small_batch_expert_kernel(
    scalar_t* __restrict__ topk_ids,
    int32_t* __restrict__ seg_indptr,
    int32_t* __restrict__ req_to_lora,
    int num_reqs,
    int64_t block_size,
    int32_t* __restrict__ expert_map,
    int num_experts,
    int max_loras,
    size_t numel,
    int max_num_tokens_padded,
    int max_num_m_blocks,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int topk_num,
    int32_t* total_tokens_post_pad,
    int32_t* adapter_enabled,
    int32_t* lora_ids,
    int32_t* token_mask,
    bool has_expert_map) {
  int lora_idx = blockIdx.x;
  int lora_id = lora_ids[lora_idx];
  if (lora_id == -1 || adapter_enabled[lora_id] == 0) {
    return;
  }

  int num_tokens = numel / topk_num;
  int lora_offset = lora_id * num_tokens;

  // 1. Parallel Clear (Reset mask to 0)
  // All threads help clear the mask for this adapter
  for (int i = threadIdx.x; i < num_tokens; i += blockDim.x) {
    token_mask[lora_offset + i] = 0;
  }

  // Initialize output counter
  if (threadIdx.x == 0) {
    total_tokens_post_pad[lora_id] = 0;
  }

  __syncthreads();

  // 2. Segment-based Fill
  // Iterate over requests. If a request matches this LoRA, fill its range.
  for (int r = 0; r < num_reqs; ++r) {
    if (req_to_lora[r] == lora_id) {
      int start = seg_indptr[r];
      int end = seg_indptr[r + 1];

      // Parallel Fill: All threads help mark this segment as "1"
      for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
        token_mask[lora_offset + i] = 1;
      }
    }
  }

  __syncthreads();

  _moe_align_block_size_small_batch_expert<scalar_t, fill_threads>(
      topk_ids,
      sorted_token_ids,
      expert_ids,
      total_tokens_post_pad,
      expert_map,
      num_experts,
      block_size,
      numel,
      max_num_tokens_padded,
      max_num_m_blocks,
      -1,  // inactive_expert_id padding
      lora_id,
      topk_num,
      &token_mask[(lora_id * num_tokens)],
      has_expert_map);
}

}  // namespace moe

template <typename scalar_t>
struct MoeLoraAlignBlockSizeKernel {
  static void
  run(tvm::ffi::TensorView topk_ids,
      tvm::ffi::TensorView seg_indptr,
      tvm::ffi::TensorView req_to_lora,
      int64_t num_experts,
      int64_t block_size,
      int64_t max_loras,
      int64_t max_num_tokens_padded,
      int64_t max_num_m_blocks,
      tvm::ffi::TensorView sorted_token_ids,
      tvm::ffi::TensorView expert_ids,
      tvm::ffi::TensorView num_tokens_post_pad,
      tvm::ffi::TensorView adapter_enabled,
      tvm::ffi::TensorView lora_ids,
      tvm::ffi::Optional<tvm::ffi::TensorView> maybe_expert_map,
      tvm::ffi::TensorView cumsum_buffer,
      tvm::ffi::TensorView token_mask) {
    using namespace host;

    const int topk_num = topk_ids.size(1);

    RuntimeCheck(block_size > 0 && block_size <= INT32_MAX, "block_size must be in [1, INT32_MAX], got ", block_size);

    int device_max_shared_mem;
    auto device = topk_ids.device();
    int dev_id = device.device_id;
    RuntimeDeviceCheck(cudaDeviceGetAttribute(&device_max_shared_mem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev_id));
    const cudaStream_t stream = LaunchKernel::resolve_device(device);

    int64_t padded_num_experts = ((num_experts + WARP_SIZE - 1) / WARP_SIZE) * WARP_SIZE;

    // BlockScan uses 1024 threads and assigns one thread per expert.
    RuntimeCheck(
        num_experts > 0 && padded_num_experts < 1024,
        "num_experts must be > 0 and padded_num_experts must be < 1024, got num_experts=",
        num_experts,
        " padded_num_experts=",
        padded_num_experts);

    int32_t* token_mask_ptr = static_cast<int32_t*>(token_mask.data_ptr());

    bool has_expert_map = maybe_expert_map.has_value();
    int32_t* expert_map_ptr = nullptr;
    if (has_expert_map) {
      expert_map_ptr = static_cast<int32_t*>(maybe_expert_map.value().data_ptr());
    }
    int num_reqs = seg_indptr.size(0) - 1;

    bool small_batch_expert_mode = (topk_ids.numel() < 1024) && (num_experts <= 64);

    if (small_batch_expert_mode) {
      const int32_t num_thread = std::max((int32_t)num_experts, 128);
      const int32_t shared_mem = (num_thread + 1) * num_experts * sizeof(int32_t) + (num_experts + 1) * sizeof(int32_t);
      if (shared_mem > device_max_shared_mem) {
        RuntimeCheck(false, "Shared memory usage exceeds device limit.");
      }

      // threadIdx.x >= fill_threads: counting experts and aligning
      // threadIdx.x < fill_threads: filling sorted_token_ids
      constexpr int32_t fill_threads = 256;

      dim3 blockDim(num_thread + fill_threads);
      auto kernel = moe::moe_lora_align_block_size_small_batch_expert_kernel<scalar_t, fill_threads>;
      const auto fptr = std::bit_cast<const void*>(kernel);
      RuntimeDeviceCheck(cudaFuncSetAttribute(fptr, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_mem));

      LaunchKernel(dim3(max_loras), blockDim, stream, shared_mem)(
          kernel,
          static_cast<scalar_t*>(topk_ids.data_ptr()),
          static_cast<int32_t*>(seg_indptr.data_ptr()),
          static_cast<int32_t*>(req_to_lora.data_ptr()),
          num_reqs,
          block_size,
          expert_map_ptr,
          num_experts,
          max_loras,
          topk_ids.numel(),
          max_num_tokens_padded,
          max_num_m_blocks,
          static_cast<int32_t*>(sorted_token_ids.data_ptr()),
          static_cast<int32_t*>(expert_ids.data_ptr()),
          topk_num,
          static_cast<int32_t*>(num_tokens_post_pad.data_ptr()),
          static_cast<int32_t*>(adapter_enabled.data_ptr()),
          static_cast<int32_t*>(lora_ids.data_ptr()),
          token_mask_ptr,
          has_expert_map);

    } else {
      int num_thread = 1024;
      dim3 blockDim(num_thread);
      size_t num_warps = CEILDIV(padded_num_experts, WARP_SIZE);

      size_t shared_mem_size = num_warps * WARP_SIZE * sizeof(int32_t);

      auto align_kernel = moe::moe_lora_align_block_size_kernel<scalar_t>;

      // launch two threadblocks for each lora
      // blockIdx.x % 2 == 0: counting experts and aligning
      // blockIdx.x % 2 == 1: filling sorted_token_ids
      LaunchKernel(dim3(max_loras * 2), blockDim, stream, shared_mem_size)(
          align_kernel,
          static_cast<scalar_t*>(topk_ids.data_ptr()),
          static_cast<int32_t*>(seg_indptr.data_ptr()),
          static_cast<int32_t*>(req_to_lora.data_ptr()),
          num_reqs,
          block_size,
          expert_map_ptr,
          num_experts,
          max_loras,
          topk_ids.numel(),
          max_num_tokens_padded,
          max_num_m_blocks,
          static_cast<int32_t*>(sorted_token_ids.data_ptr()),
          static_cast<int32_t*>(expert_ids.data_ptr()),
          topk_num,
          static_cast<int32_t*>(num_tokens_post_pad.data_ptr()),
          static_cast<int32_t*>(adapter_enabled.data_ptr()),
          static_cast<int32_t*>(cumsum_buffer.data_ptr()),
          WARP_SIZE,
          padded_num_experts,
          static_cast<int32_t*>(lora_ids.data_ptr()),
          token_mask_ptr,
          has_expert_map);

      if (topk_ids.numel() > 0 && max_loras > 0) {
        const size_t numel = topk_ids.numel();
        const int block_threads = std::min(256, (int)num_thread);
        const int actual_blocks =
            static_cast<int>(std::min<size_t>(CEILDIV(numel, static_cast<size_t>(block_threads)), 65535));

        dim3 gridDims(max_loras, actual_blocks);
        auto scatter_kernel = moe::lora_count_and_sort_expert_tokens_kernel<scalar_t>;

        LaunchKernel(gridDims, dim3(block_threads), stream)(
            scatter_kernel,
            static_cast<scalar_t*>(topk_ids.data_ptr()),
            static_cast<int32_t*>(sorted_token_ids.data_ptr()),
            static_cast<int32_t*>(cumsum_buffer.data_ptr()),
            expert_map_ptr,
            numel,
            num_experts,
            max_num_tokens_padded,
            topk_num,
            token_mask_ptr,
            static_cast<int32_t*>(lora_ids.data_ptr()),
            static_cast<int32_t*>(adapter_enabled.data_ptr()),
            has_expert_map);

        const size_t num_words_64 = CEILDIV(numel, static_cast<size_t>(32));
        const uint32_t num_words = num_words_64 <= moe::kBucketSortSmemMax ? static_cast<uint32_t>(num_words_64)
                                                                           : (moe::kBucketSortSmemMax + 1u);
        const size_t min_smem_elems = std::min<size_t>(numel, moe::kBucketBitmapMinCount);
        const uint32_t smem_cap = static_cast<uint32_t>(std::min<size_t>(
            std::max<size_t>(min_smem_elems, num_words_64), static_cast<size_t>(moe::kBucketSortSmemMax)));
        const size_t sort_smem = static_cast<size_t>(smem_cap) * sizeof(int32_t);
        LaunchKernel(
            dim3(static_cast<uint32_t>(num_experts), static_cast<uint32_t>(max_loras)),
            dim3(moe::kBucketSortThreads),
            stream,
            sort_smem)(
            moe::lora_sort_expert_buckets_kernel,
            static_cast<int32_t*>(sorted_token_ids.data_ptr()),
            static_cast<int32_t*>(expert_ids.data_ptr()),
            static_cast<int32_t*>(cumsum_buffer.data_ptr()),
            static_cast<int32_t>(num_experts),
            static_cast<int32_t>(block_size),
            static_cast<int32_t>(max_num_tokens_padded),
            static_cast<int32_t>(max_num_m_blocks),
            static_cast<int32_t*>(lora_ids.data_ptr()),
            static_cast<int32_t*>(adapter_enabled.data_ptr()),
            num_words,
            smem_cap);
      }
    }
  }
};

}  // namespace sglang
