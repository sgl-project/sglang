#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/deepseek_v4/kvcacheio.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <initializer_list>
#include <stdexcept>
#include <stdint.h>
#include <string>

namespace sglang {

#ifdef USE_ROCM
// The JIT passes the wave size on wave32 GPUs (gfx1250); wave64 keeps this default.
#ifndef SGL_ROCM_WARP_SIZE
#define SGL_ROCM_WARP_SIZE 64
#endif
constexpr int WARP_SIZE = SGL_ROCM_WARP_SIZE;
using BallotMask = uint64_t;
constexpr BallotMask FULL_WARP_MASK = 0xFFFFFFFFFFFFFFFFull;
#else
constexpr int WARP_SIZE = 32;
using BallotMask = unsigned int;
constexpr BallotMask FULL_WARP_MASK = 0xFFFFFFFFu;
#endif
constexpr int32_t TOKEN_HIT = 0xFFFFFFFF;
constexpr int32_t HASH_EMPTY = -1;

// Knuth multiplicative hash for open-addressing table of size hash_size.
__device__ __forceinline__ int hash_slot(int32_t key, int hash_size) {
  return ((uint32_t)key * 2654435761u) % (uint32_t)hash_size;
}

#ifdef USE_ROCM
// 128-bit vector type used by the wide copy path below.
using TransferVec4 = __attribute__((__vector_size__(4 * sizeof(uint32_t)))) uint32_t;

__device__ __forceinline__ void transfer_item_warp(
    int32_t lane_id, const void* __restrict__ src_addr, void* __restrict__ dst_addr, int64_t item_size_bytes) {
  const auto src = static_cast<const char*>(src_addr);
  auto dst = static_cast<char*>(dst_addr);

  // Wide path: one 128-bit dwordx4 per lane instead of two 64-bit dwordx2,
  // which halves the load/store instruction count and the number of serialized
  // round trips per item. The source is usually pinned host DRAM, so those
  // round trips are what the copy is actually paying for.
  //
  // Gated on item_size_bytes >= WARP_SIZE * 16, and this gate is load-bearing:
  // a 16B-per-lane step only covers item_size_bytes/16 lanes, so below that
  // threshold the wide path idles part of the wavefront while needing the same
  // number of iterations as the 8B path. Measured on MI355X (gfx950, wave64)
  // with 512B items, ungated widening was 14-22% SLOWER because 512/16 = 32
  // lanes work instead of 512/8 = 64. At 1024B (= WARP_SIZE * 16) the whole
  // wavefront stays busy and the item moves in a single instruction per lane.
  //
  // The load is non-temporal because these items are streamed in once; there
  // is no reuse to preserve and they should not evict resident lines from
  // L2/MALL. The store is deliberately left cached: its destination is the
  // device buffer that the attention kernel reads immediately afterwards.
  int64_t byte_pos = 0;
  const bool aligned_16b = ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 0xF) == 0;
  const bool wide_fills_wave = item_size_bytes >= static_cast<int64_t>(WARP_SIZE) * 16;
  if (aligned_16b && wide_fills_wave) {
    constexpr int64_t kVecBytes = static_cast<int64_t>(sizeof(TransferVec4));
    const int64_t vec_count = item_size_bytes / kVecBytes;
    const auto src_vec = reinterpret_cast<const TransferVec4*>(src);
    auto dst_vec = reinterpret_cast<TransferVec4*>(dst);
    for (int64_t i = lane_id; i < vec_count; i += WARP_SIZE) {
      dst_vec[i] = __builtin_nontemporal_load(&src_vec[i]);
    }
    byte_pos = vec_count * kVecBytes;
  }

  // 64-bit path: covers the unaligned case in full, and the <= 8-byte
  // remainder the wide path leaves behind.
  const int64_t word_count = item_size_bytes / static_cast<int64_t>(sizeof(uint64_t));
  const int64_t word_start = byte_pos / static_cast<int64_t>(sizeof(uint64_t));
  const auto src_words = reinterpret_cast<const uint64_t*>(src);
  auto dst_words = reinterpret_cast<uint64_t*>(dst);
  for (int64_t i = word_start + lane_id; i < word_count; i += WARP_SIZE) {
    dst_words[i] = src_words[i];
  }

  const int64_t tail_start = word_count * static_cast<int64_t>(sizeof(uint64_t));
  for (int64_t i = tail_start + lane_id; i < item_size_bytes; i += WARP_SIZE) {
    dst[i] = src[i];
  }
}

// Copies one DSv4 C4 token as a single 73-word space instead of two separate
// transfer_item_warp calls.
//
// A token is a 576B value and an 8B scale that sit in different runs of the
// page row, so it cannot be moved as one contiguous range. Copying the two
// pieces separately costs three wavefront passes on wave64 -- 64 value words,
// 8 value words, then 1 scale word -- and because item_size_bytes reaches
// transfer_item_warp as a runtime argument the compiler keeps the value copy
// as a rolled loop with s_waitcnt vmcnt(0) inside it, so all three passes
// serialize on host memory latency. Walking one 73-word space puts the value
// tail and the scale in the same pass, and the pass count being a compile-time
// constant lets both loads issue before either store, leaving one exposed
// round trip instead of three. This is the same shape as the CUDA
// device::hisparse::transfer_item, adapted to wave64.
__device__ __forceinline__ void transfer_dsv4_item_warp(
    int32_t lane_id,
    const int64_t* __restrict__ src_value,
    const int64_t* __restrict__ src_scale,
    int64_t* __restrict__ dst_value,
    int64_t* __restrict__ dst_scale) {
  constexpr int32_t kValueWords = static_cast<int32_t>(device::hisparse::kValueBytes / sizeof(int64_t));
  constexpr int32_t kTotalWords = static_cast<int32_t>(device::hisparse::kItemBytes / sizeof(int64_t));
  constexpr int32_t kPasses = (kTotalWords + WARP_SIZE - 1) / WARP_SIZE;
  static_assert(device::hisparse::kValueBytes % sizeof(int64_t) == 0, "value must be whole 64-bit words");
  static_assert(device::hisparse::kScaleBytes % sizeof(int64_t) == 0, "scale must be whole 64-bit words");

  const int64_t* src_slot[kPasses];
  int64_t* dst_slot[kPasses];
  int64_t staged[kPasses];

#pragma unroll
  for (int32_t p = 0; p < kPasses; ++p) {
    const int32_t i = p * WARP_SIZE + lane_id;
    const bool is_value = i < kValueWords;
    const bool is_scale = !is_value && i < kTotalWords;
    src_slot[p] = is_value ? src_value + i : (is_scale ? src_scale + (i - kValueWords) : nullptr);
    dst_slot[p] = is_value ? dst_value + i : (is_scale ? dst_scale + (i - kValueWords) : nullptr);
    if (src_slot[p] != nullptr) {
      staged[p] = *src_slot[p];
    }
  }

#pragma unroll
  for (int32_t p = 0; p < kPasses; ++p) {
    if (dst_slot[p] != nullptr) {
      *dst_slot[p] = staged[p];
    }
  }
}
#else
__device__ __forceinline__ void
transfer_item_warp(int32_t lane_id, const void* src_addr, void* dst_addr, int64_t item_size_bytes) {
  // 128-bit bulk transfer via paired 64-bit loads (avoids alignment issues with uint4)
  const int total_pairs = item_size_bytes / 16;  // number of 16-byte chunks
  {
    const uint64_t* __restrict__ src = static_cast<const uint64_t*>(src_addr);
    uint64_t* __restrict__ dst = static_cast<uint64_t*>(dst_addr);
    // Per 1 KiB chunk a lane loads both of its 16 B pairs before storing either,
    // so a 656 B MLA row waits one host round trip, not two; ptxas can sink .nc loads below stores, so check the SASS.
    constexpr int kPairsPerLane = 2;
#pragma unroll 1
    for (int p0 = 0; p0 < total_pairs; p0 += WARP_SIZE * kPairsPerLane) {
      uint64_t lo[kPairsPerLane], hi[kPairsPerLane];
#pragma unroll
      for (int k = 0; k < kPairsPerLane; ++k) {
        const int j = p0 + k * WARP_SIZE + lane_id;
        if (j < total_pairs) {
          asm volatile("ld.global.nc.v2.b64 {%0,%1},[%2];" : "=l"(lo[k]), "=l"(hi[k]) : "l"(src + j * 2) : "memory");
        }
      }
#pragma unroll
      for (int k = 0; k < kPairsPerLane; ++k) {
        const int j = p0 + k * WARP_SIZE + lane_id;
        if (j < total_pairs) {
          asm volatile("st.global.cg.v2.b64 [%0],{%1,%2};" ::"l"(dst + j * 2), "l"(lo[k]), "l"(hi[k]) : "memory");
        }
      }
    }
  }

  // Tail: 64-bit for remaining 8-byte chunk (if item_size not multiple of 16)
  const int tail_8B = (item_size_bytes - total_pairs * 16) / 8;
  if (tail_8B > 0 && lane_id < tail_8B) {
    const uint64_t* __restrict__ src8 =
        reinterpret_cast<const uint64_t*>(static_cast<const char*>(src_addr) + total_pairs * 16);
    uint64_t* __restrict__ dst8 = reinterpret_cast<uint64_t*>(static_cast<char*>(dst_addr) + total_pairs * 16);
    uint64_t tmp;
    asm volatile("ld.global.nc.b64 %0,[%1];" : "=l"(tmp) : "l"(src8 + lane_id) : "memory");
    asm volatile("st.global.cg.b64 [%0],%1;" ::"l"(dst8 + lane_id), "l"(tmp) : "memory");
  }
}
#endif

__device__ __forceinline__ int popc_mask(BallotMask mask) {
#ifdef USE_ROCM
  return __popcll(mask);
#else
  return __popc(mask);
#endif
}

// Copy one missed item host->device with one warp. Shared by the fused swap-in
// kernel and copy_cache_planned_kernel so the layout dispatch cannot drift.
template <bool IsMLA, bool IsDsv4Layout>
__device__ __forceinline__ void copy_miss_item(
    int32_t lane_id,
    const void* __restrict__ host_cache_k,
    const void* __restrict__ host_cache_v,
    void* __restrict__ device_buffer_k,
    void* __restrict__ device_buffer_v,
    int64_t src_loc,
    int64_t dst_loc,
    int64_t item_size_bytes,
    // Distance between consecutive host rows: item_size_bytes for a layer-first
    // host pool, a multiple of the cell for one that interleaves layers within a
    // token (HiCache's page_first). Either way the copy moves item_size_bytes.
    int64_t host_row_bytes) {
  static_assert(!IsDsv4Layout || IsMLA, "DSv4 page-padded layout is K-only (MLA).");
  if constexpr (IsDsv4Layout) {
#ifdef USE_ROCM
    // ROCm path: host cache and device buffer both use the page-padded C4
    // layout (same as the write path and the CUDA branch). We can't reuse
    // device::hisparse::transfer_item here because its warp logic is hardcoded
    // to a 32-lane warp; on wavefront64 we use transfer_dsv4_item_warp, which
    // moves the value and the scale in one warp-width-agnostic copy.
    using namespace device::hisparse;
    const auto [dst_value_ptr, dst_scale_ptr] = get_pointer_paged(device_buffer_k, static_cast<int32_t>(dst_loc));
    const auto [src_value_ptr, src_scale_ptr] =
        get_pointer_paged(const_cast<void*>(host_cache_k), static_cast<int32_t>(src_loc));
    transfer_dsv4_item_warp(lane_id, src_value_ptr, src_scale_ptr, dst_value_ptr, dst_scale_ptr);
#else
    // CUDA path: page-padded device layout + page-padded host layout, K-only.
    // The host cache is pinned DRAM but uses the same row layout as the GPU C4
    // cache, so use the page-padded address calculation for both ends.
    device::hisparse::transfer_item(
        /*dst_cache=*/device_buffer_k,
        /*src_cache=*/const_cast<void*>(host_cache_k),
        /*dst_index=*/static_cast<int32_t>(dst_loc),
        /*src_index=*/static_cast<int32_t>(src_loc));
#endif
  } else {
    // Generic path: device linear at item_size_bytes, host linear at
    // host_row_bytes (the same for a layer-first host pool).
    const auto src_k = static_cast<const char*>(host_cache_k) + src_loc * host_row_bytes;
    auto dst_k = static_cast<char*>(device_buffer_k) + dst_loc * item_size_bytes;
    transfer_item_warp(lane_id, src_k, dst_k, item_size_bytes);

    if constexpr (!IsMLA) {
      const auto src_v = static_cast<const char*>(host_cache_v) + src_loc * host_row_bytes;
      auto dst_v = static_cast<char*>(device_buffer_v) + dst_loc * item_size_bytes;
      transfer_item_warp(lane_id, src_v, dst_v, item_size_bytes);
    }
  }
}

template <int BLOCK_SIZE>
__global__ __launch_bounds__(BLOCK_SIZE, 1) void transfer_cache_dsv4_mla_kernel(
    void** src_caches,
    void** dst_caches,
    const int64_t* src_indices,
    const int64_t* dst_indices,
    uint32_t num_items,
    uint32_t num_layers) {
  const int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
  constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
  const int total_warps = gridDim.x * NUM_WARPS;

  for (uint32_t i = global_tid / WARP_SIZE; i < num_items; i += total_warps) {
    const int32_t src_index = static_cast<int32_t>(src_indices[i]);
    const int32_t dst_index = static_cast<int32_t>(dst_indices[i]);
    for (uint32_t layer_id = 0; layer_id < num_layers; ++layer_id) {
      device::hisparse::transfer_item(
          /*dst_cache=*/dst_caches[layer_id],
          /*src_cache=*/src_caches[layer_id],
          /*dst_index=*/dst_index,
          /*src_index=*/src_index);
    }
  }
}

template <int BLOCK_SIZE>
void transfer_cache_dsv4_mla(
    tvm::ffi::TensorView src_ptrs,
    tvm::ffi::TensorView dst_ptrs,
    tvm::ffi::TensorView src_indices,
    tvm::ffi::TensorView dst_indices) {
  using namespace host;
  auto N = SymbolicSize{"num_items"};
  auto L = SymbolicSize{"num_layers"};
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();
  TensorMatcher({L}).with_dtype<uint64_t>().with_device(device).verify(src_ptrs).verify(dst_ptrs);
  TensorMatcher({N}).with_dtype<int64_t>().with_device(device).verify(src_indices).verify(dst_indices);

  const auto num_items = static_cast<uint32_t>(N.unwrap());
  if (num_items == 0) {
    return;
  }
  const auto num_layers = static_cast<uint32_t>(L.unwrap());
  const int num_warps = BLOCK_SIZE / WARP_SIZE;
  const int grid = (num_items + num_warps - 1) / num_warps;
  LaunchKernel(grid, BLOCK_SIZE, device.unwrap())(
      transfer_cache_dsv4_mla_kernel<BLOCK_SIZE>,
      static_cast<void**>(src_ptrs.data_ptr()),
      static_cast<void**>(dst_ptrs.data_ptr()),
      static_cast<const int64_t*>(src_indices.data_ptr()),
      static_cast<const int64_t*>(dst_indices.data_ptr()),
      num_items,
      num_layers);
}

__device__ __forceinline__ int warp_inclusive_scan(int* s_data, int lane_id, int offset, int count, int accumulator) {
  int idx = lane_id + offset;
  int val = (idx < count) ? s_data[idx] : 0;

#pragma unroll
  for (int i = 1; i < WARP_SIZE; i *= 2) {
    int n = __shfl_up_sync(FULL_WARP_MASK, val, i);
    if (lane_id >= i) val += n;
  }
  val += accumulator;
  if (idx < count) {
    s_data[idx] = val;
  }
  accumulator = __shfl_sync(FULL_WARP_MASK, val, WARP_SIZE - 1);
  return accumulator;
}

// Shared memory size calculation for dynamic allocation.
// Layout: int32_t region (4-byte aligned) followed by int16_t region (2-byte aligned).
template <int NUM_TOP_K, int HOT_BUFFER_SIZE>
struct SmemLayout {
  static constexpr int HASH_SIZE = NUM_TOP_K * 2;
  static constexpr int NUM_BUFFER_CHUNKS = (HOT_BUFFER_SIZE + WARP_SIZE - 1) / WARP_SIZE;
  // int32_t region: top_k_tokens + chunk offsets + hash keys + hit counters
  static constexpr int TOTAL_INT32 = NUM_TOP_K + (NUM_BUFFER_CHUNKS + 1) + (NUM_BUFFER_CHUNKS + 1) + HASH_SIZE + 2;
  // int16_t region: lru_slots_out + hash_vals
  static constexpr int TOTAL_INT16 = HOT_BUFFER_SIZE + HASH_SIZE;
  static constexpr size_t BYTES = TOTAL_INT32 * sizeof(int32_t) + TOTAL_INT16 * sizeof(int16_t);
};

template <int SPARSE_BLOCK_SIZE, bool TopKIsBlocks>
__device__ __forceinline__ int32_t resolve_selected_token(const int32_t* top_k, int32_t token_index) {
  if constexpr (TopKIsBlocks) {
    const int32_t block_index = top_k[token_index / SPARSE_BLOCK_SIZE];
    if (block_index < 0) {
      return -1;
    }
    return block_index * SPARSE_BLOCK_SIZE + token_index % SPARSE_BLOCK_SIZE;
  } else {
    return top_k[token_index];
  }
}

// Each block processes one request
// req_pool_indices and seq_lens can each be int32_t or int64_t
// Layout: [HOT_BUFFER_SIZE slots for LRU] + [page_size slots for newest token]
// newest_slot is at HOT_BUFFER_SIZE (first position of extra page)
//
// IsDsv4Layout selects the miss-copy addressing:
//   false -> generic byte-stride: device + host both linear, stride = item_size_bytes
//   true  -> DSv4 page-padded device + page-padded host (kvcacheio.cuh constants)
//
// TopKIsBlocks makes the kernel consume block ids directly. It resolves token
// positions in registers and writes the flattened token-slot table expected by
// sparse attention without materializing an intermediate token-index tensor.
// RecordMissPlan normally records host locations for shared-index replay.
// LogicalPlan records request-relative rows and defers metadata updates until refill.
// SkipIO alone elides only the KV byte movement.
// PassThroughDeviceLocs preserves pool-resident positions. LateBoundHostBase
// reads the host address and byte stride on device.
template <
    int BLOCK_SIZE,
    int NUM_TOP_K,
    int HOT_BUFFER_SIZE,
    bool IsMLA,
    bool IsDsv4Layout,
    int SPARSE_BLOCK_SIZE,
    bool TopKIsBlocks,
    bool RecordMissPlan,
    bool SkipIO,
    bool PassThroughDeviceLocs,
    bool LateBoundHostBase,
    typename SeqLensT,
    typename ReqPoolIndicesT,
    bool LogicalPlan = false>
__global__ void load_cache_to_device_buffer_kernel(
    const int32_t* __restrict__ top_k,
    int32_t* __restrict__ device_buffer_tokens,
    const int64_t* __restrict__ host_cache_locs,
    const int32_t* __restrict__ device_buffer_locs,
    // [max_reqs, max_positions] pool slot per position, or < 0 once the pool has
    // given the position up. Read only when PassThroughDeviceLocs.
    const int32_t* __restrict__ device_locs,
    int64_t device_locs_stride,
    // [base address, row stride in bytes] of the host pool, read at run time.
    // Only when LateBoundHostBase; otherwise host_cache_k below is the base and
    // its rows are item_size_bytes apart.
    const int64_t* __restrict__ host_binding,
    const void* __restrict__ host_cache_k,
    const void* __restrict__ host_cache_v,
    void* __restrict__ device_buffer_k,
    void* __restrict__ device_buffer_v,
    int32_t* __restrict__ top_k_device_locs,
    const ReqPoolIndicesT* __restrict__ req_pool_indices,
    const SeqLensT* __restrict__ seq_lens,
    int16_t* __restrict__ lru_slots,
    const int32_t* __restrict__ num_real_reqs,
    int64_t buffer_stride_0,
    int64_t host_stride,
    int64_t lru_slot_stride_0,
    int64_t top_k_stride,
    int64_t top_k_device_locs_stride,
    int64_t page_size,
    int64_t item_size_bytes,
    int64_t* __restrict__ miss_src_out,
    int32_t* __restrict__ miss_dst_out,
    int32_t* __restrict__ miss_count_out,
    int64_t plan_stride,
    int16_t* __restrict__ miss_slots,
    int16_t* __restrict__ next_lru) {
  static_assert(!LogicalPlan || (RecordMissPlan && SkipIO && !LateBoundHostBase && !PassThroughDeviceLocs));
  static_assert(!IsDsv4Layout || IsMLA, "DSv4 page-padded layout is K-only (MLA).");
  static_assert(SPARSE_BLOCK_SIZE > 0, "SPARSE_BLOCK_SIZE must be positive.");
  // Cache residency and LRU replacement remain token-granular even when the
  // sparse-attention selection arrives as block ids.
  constexpr int NUM_TOP_K_TOKENS = NUM_TOP_K * (TopKIsBlocks ? SPARSE_BLOCK_SIZE : 1);
  constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
  constexpr int NUM_TOKEN_CHUNKS = (NUM_TOP_K_TOKENS + WARP_SIZE - 1) / WARP_SIZE;
  constexpr int NUM_BUFFER_CHUNKS = (HOT_BUFFER_SIZE + WARP_SIZE - 1) / WARP_SIZE;

  const int bid = blockIdx.x;
  const int tid = threadIdx.x;
  int32_t* req_top_k_device_locs = top_k_device_locs + bid * top_k_device_locs_stride;
  // Resolved once per block for the copy phase below.
  const void* const host_base = LateBoundHostBase ? reinterpret_cast<const void*>(host_binding[0]) : host_cache_k;
  const int64_t host_row_bytes = LateBoundHostBase ? host_binding[1] : item_size_bytes;

  // CUDA graph pads the batch to a captured size. Keep padded output rows
  // invalid without a separate fill kernel.
  if (bid >= num_real_reqs[0]) {
    if constexpr (LogicalPlan) {
      if (tid == 0) {
        miss_count_out[bid] = 0;
      }
    }
    for (int i = tid; i < NUM_TOP_K_TOKENS; i += BLOCK_SIZE) {
      req_top_k_device_locs[i] = -1;
    }
    return;
  }

  const int warp_id = tid / WARP_SIZE;
  const int lane_id = tid % WARP_SIZE;
  const BallotMask lanes_before = (BallotMask(1) << lane_id) - BallotMask(1);

  const int64_t rid = req_pool_indices[bid];
  const int64_t seq_len = seq_lens[bid];

  // Calculate offsets for this request
  const int32_t* req_top_k = top_k + bid * top_k_stride;

  const int64_t buffer_offset = rid * buffer_stride_0;
  int32_t* req_device_buffer_tokens = device_buffer_tokens + buffer_offset;
  const int32_t* req_device_buffer_locs = device_buffer_locs + buffer_offset;
  const int64_t* req_host_cache_locs = LogicalPlan ? nullptr : host_cache_locs + rid * host_stride;
  int16_t* req_lru_slots = lru_slots + rid * lru_slot_stride_0;
  const int32_t* req_device_locs = PassThroughDeviceLocs ? device_locs + rid * device_locs_stride : nullptr;

  // Fast path: short sequences have all tokens in the device buffer in order.
  if (!PassThroughDeviceLocs && seq_len <= HOT_BUFFER_SIZE) {
    if constexpr (LogicalPlan) {
      for (int i = tid; i < HOT_BUFFER_SIZE; i += BLOCK_SIZE) {
        next_lru[bid * HOT_BUFFER_SIZE + i] = req_lru_slots[i];
      }
    }
    const int count = (seq_len < NUM_TOP_K_TOKENS) ? static_cast<int>(seq_len) : NUM_TOP_K_TOKENS;
    for (int i = tid; i < NUM_TOP_K_TOKENS; i += BLOCK_SIZE) {
      int32_t device_loc = -1;
      const int32_t token_pos = resolve_selected_token<SPARSE_BLOCK_SIZE, TopKIsBlocks>(req_top_k, i);
      if constexpr (TopKIsBlocks) {
        if (token_pos >= 0 && token_pos < seq_len) {
          device_loc = req_device_buffer_locs[token_pos];
        }
      } else if ((LogicalPlan || i < count) && token_pos >= 0 && token_pos < seq_len) {
        device_loc = req_device_buffer_locs[token_pos];
      }
      req_top_k_device_locs[i] = device_loc;
    }
    // Short sequences load nothing from host: an empty miss plan for this request.
    if constexpr (RecordMissPlan) {
      if (tid == 0) {
        miss_count_out[bid] = 0;
      }
    }
    return;
  }

  // Dynamic shared memory layout: int32_t arrays first, then int16_t arrays.
  extern __shared__ char smem_raw[];
  using Layout = SmemLayout<NUM_TOP_K_TOKENS, HOT_BUFFER_SIZE>;
  constexpr int HASH_SIZE = Layout::HASH_SIZE;

  int32_t* smem_i32 = reinterpret_cast<int32_t*>(smem_raw);
  // Top-k token positions; reused as miss-token scratch in the copy phase
  int32_t* s_top_k_tokens = smem_i32;
  // Prefix-sum offsets for hit counting and miss counting
  int32_t* s_chunk_offset = s_top_k_tokens + NUM_TOP_K_TOKENS;
  // Prefix-sum offsets for evictable counting
  int32_t* s_evict_chunk_offset = s_chunk_offset + (NUM_BUFFER_CHUNKS + 1);
  // Open-addressing hash table: top-k token_id -> top-k index (keys)
  int32_t* s_hash_keys = s_evict_chunk_offset + (NUM_BUFFER_CHUNKS + 1);
  // Scalar counters
  int32_t& s_total_hits = s_hash_keys[HASH_SIZE];
  int32_t& s_total_misses = s_hash_keys[HASH_SIZE + 1];

  int16_t* smem_i16 = reinterpret_cast<int16_t*>(smem_i32 + Layout::TOTAL_INT32);
  // Compacted slot ordering: [hits fwd->  ...  <-evictables bwd]
  int16_t* s_lru_slots_out = smem_i16;
  // Open-addressing hash table: top-k token_id -> top-k index (values)
  int16_t* s_hash_vals = s_lru_slots_out + HOT_BUFFER_SIZE;

  // Initialize shared memory: counters, hash table, prefix-sum offsets.
  if (tid == 0) {
    s_total_hits = 0;
    s_total_misses = 0;
  }
  for (int i = tid; i < HASH_SIZE; i += BLOCK_SIZE) {
    s_hash_keys[i] = HASH_EMPTY;
  }
  for (int i = tid; i < NUM_BUFFER_CHUNKS + 1; i += BLOCK_SIZE) {
    s_chunk_offset[i] = 0;
    s_evict_chunk_offset[i] = 0;
  }
  __syncthreads();

  const int newest_slot = HOT_BUFFER_SIZE;
  const int32_t newest_token = seq_len - 1;

  // Insert top-k tokens into shared-memory hash table.
  bool duplicate = false;
  for (int i = tid; i < NUM_TOP_K_TOKENS; i += BLOCK_SIZE) {
    const int32_t token_idx = resolve_selected_token<SPARSE_BLOCK_SIZE, TopKIsBlocks>(req_top_k, i);
    if (token_idx < 0 || token_idx >= seq_len) {
      s_top_k_tokens[i] = TOKEN_HIT;
      req_top_k_device_locs[i] = -1;
      continue;
    }
    if constexpr (PassThroughDeviceLocs) {
      const int32_t pool_loc = req_device_locs[token_idx];
      if (pool_loc >= 0) {
        s_top_k_tokens[i] = TOKEN_HIT;
        req_top_k_device_locs[i] = pool_loc;
        continue;
      }
    }
    if (!PassThroughDeviceLocs && token_idx == newest_token) {
      // If topk includes the latest token, bind its canonical occurrence to newest_slot (at HOT_BUFFER_SIZE) and mark
      // it as a hit. newest_slot is at the first position of the extra page, excluded from LRU tracking.
      s_top_k_tokens[i] = TOKEN_HIT;
      req_top_k_device_locs[i] = req_device_buffer_locs[newest_slot];
    } else {
      int slot = hash_slot(token_idx, HASH_SIZE);
      while (true) {
        if constexpr (LogicalPlan) {
          // Store an occurrence index until the first occurrence is known. All
          // contenders for a bucket resolve to the same immutable input token.
          const int old = atomicCAS(&s_hash_keys[slot], HASH_EMPTY, i);
          if (old == HASH_EMPTY) break;
          if (resolve_selected_token<SPARSE_BLOCK_SIZE, TopKIsBlocks>(req_top_k, old) == token_idx) {
            atomicMin(&s_hash_keys[slot], i);
            duplicate = true;
            break;
          }
        } else {
          int32_t old = atomicCAS(&s_hash_keys[slot], HASH_EMPTY, token_idx);
          if (old == HASH_EMPTY || old == token_idx) {
            s_hash_vals[slot] = static_cast<int16_t>(i);
            break;
          }
        }
        slot = (slot + 1) % HASH_SIZE;
      }
      s_top_k_tokens[i] = LogicalPlan ? slot : token_idx;
    }
  }
  if constexpr (LogicalPlan) {
    duplicate = __syncthreads_or(duplicate);
    // Restore the token -> first index table used by the shared LRU pass.
    for (int h = tid; h < HASH_SIZE; h += BLOCK_SIZE) {
      const int first = s_hash_keys[h];
      if (first != HASH_EMPTY) {
        s_hash_vals[h] = static_cast<int16_t>(first);
        s_hash_keys[h] = resolve_selected_token<SPARSE_BLOCK_SIZE, TopKIsBlocks>(req_top_k, first);
      }
    }
    __syncthreads();
    for (int i = tid; i < NUM_TOP_K_TOKENS; i += BLOCK_SIZE) {
      const int h = s_top_k_tokens[i];
      if (h == TOKEN_HIT) continue;
      if (duplicate && s_hash_vals[h] != i) {
        // Keep duplicate references below TOKEN_HIT until all slots are resolved.
        s_top_k_tokens[i] = -2 - s_hash_vals[h];
      } else {
        s_top_k_tokens[i] = s_hash_keys[h];
      }
    }
  }
  __syncthreads();

  constexpr int ITERATIONS_PER_WARP_BUFFER = (NUM_BUFFER_CHUNKS + NUM_WARPS - 1) / NUM_WARPS;
  int total_hit_count = 0;
  int total_evict_count = 0;
  for (int iter = 0; iter < ITERATIONS_PER_WARP_BUFFER; iter++) {
    int chunk_idx = warp_id + iter * NUM_WARPS;
    bool has_valid_chunk = chunk_idx < NUM_BUFFER_CHUNKS;

    const int slot_idx = chunk_idx * WARP_SIZE + lane_id;
    const bool has_valid_slot = has_valid_chunk && (slot_idx < HOT_BUFFER_SIZE);
    const int16_t buf_slot = has_valid_slot ? req_lru_slots[slot_idx] : -1;
    int32_t my_buffer_token = (buf_slot >= 0) ? req_device_buffer_tokens[buf_slot] : -1;
    int my_found_top_k_idx = -1;
    if (my_buffer_token >= 0) {
      int h = hash_slot(my_buffer_token, HASH_SIZE);
      while (true) {
        int32_t k = s_hash_keys[h];
        if (k == my_buffer_token) {
          my_found_top_k_idx = static_cast<int32_t>(s_hash_vals[h]);
          break;
        }
        if (k == HASH_EMPTY) break;
        h = (h + 1) % HASH_SIZE;
      }
    }
    bool is_hit = my_found_top_k_idx >= 0;
    bool is_evictable = has_valid_slot && !is_hit;

    // Record hits
    if (is_hit) {
      s_top_k_tokens[my_found_top_k_idx] = TOKEN_HIT;
      req_top_k_device_locs[my_found_top_k_idx] = req_device_buffer_locs[buf_slot];
    }

    int local_hit_offset = 0;
    int local_evict_offset = 0;
    if (has_valid_chunk) {
      const BallotMask hit_mask = __ballot_sync(FULL_WARP_MASK, is_hit);
      const BallotMask evict_mask = __ballot_sync(FULL_WARP_MASK, is_evictable);
      local_hit_offset = popc_mask(hit_mask & lanes_before);
      local_evict_offset = popc_mask(evict_mask & lanes_before);
      if (lane_id == 0) {
        s_chunk_offset[chunk_idx + 1] = popc_mask(hit_mask);
        s_evict_chunk_offset[chunk_idx + 1] = popc_mask(evict_mask);
      }
    }
    __syncthreads();

    if (warp_id == 0) {
      // Each iteration produces NUM_WARPS chunks, not a full warp of chunks.
      const int scan_offset = iter * NUM_WARPS + 1;
      const int scan_count = min(scan_offset + NUM_WARPS, NUM_BUFFER_CHUNKS + 1);
      total_hit_count = warp_inclusive_scan(s_chunk_offset, lane_id, scan_offset, scan_count, total_hit_count);
      total_evict_count =
          warp_inclusive_scan(s_evict_chunk_offset, lane_id, scan_offset, scan_count, total_evict_count);

      if (tid == 0) {
        s_total_hits = total_hit_count;
      }
    }
    __syncthreads();

    // Hits grow forward from index 0
    if (is_hit) {
      int hit_offset = s_chunk_offset[chunk_idx] + local_hit_offset;
      s_lru_slots_out[hit_offset] = buf_slot;
    }
    // Evictables grow backward from HOT_BUFFER_SIZE - 1
    if (is_evictable) {
      int evict_offset = s_evict_chunk_offset[chunk_idx] + local_evict_offset;
      s_lru_slots_out[HOT_BUFFER_SIZE - 1 - evict_offset] = buf_slot;
    }
  }
  __syncthreads();

  // Reset offsets for the miss counting phase (only NUM_TOKEN_CHUNKS + 1 entries needed).
  for (int i = tid; i < NUM_TOKEN_CHUNKS + 1; i += BLOCK_SIZE) {
    s_chunk_offset[i] = 0;
  }
  __syncthreads();

  // Third pass to identify misses and their evictable slots
  int total_misses = 0;
  constexpr int ITERATIONS_PER_WARP_TOKEN = (NUM_TOKEN_CHUNKS + NUM_WARPS - 1) / NUM_WARPS;
  for (int iter = 0; iter < ITERATIONS_PER_WARP_TOKEN; iter++) {
    int chunk_idx = warp_id + iter * NUM_WARPS;
    bool has_valid_chunk = chunk_idx < NUM_TOKEN_CHUNKS;

    const int chunk_token_start = chunk_idx * WARP_SIZE;
    const int my_token_idx = chunk_token_start + lane_id;
    const bool has_valid_token = has_valid_chunk && (my_token_idx < NUM_TOP_K_TOKENS);

    int32_t my_token = 0;
    bool is_miss = false;
    int local_miss_offset = 0;

    if (has_valid_token) {
      is_miss = LogicalPlan ? s_top_k_tokens[my_token_idx] >= 0 : s_top_k_tokens[my_token_idx] != TOKEN_HIT;
      if (is_miss) {
        my_token = s_top_k_tokens[my_token_idx];
      }
    }

    if (has_valid_chunk) {
      const BallotMask miss_mask = __ballot_sync(FULL_WARP_MASK, is_miss);
      local_miss_offset = popc_mask(miss_mask & lanes_before);
      const int warp_miss_count = popc_mask(miss_mask);
      if (lane_id == 0) {
        s_chunk_offset[chunk_idx + 1] = warp_miss_count;
      }
    }
    __syncthreads();

    if (warp_id == 0) {
      const int scan_offset = iter * NUM_WARPS + 1;
      const int scan_count = min(scan_offset + NUM_WARPS, NUM_TOKEN_CHUNKS + 1);
      total_misses = warp_inclusive_scan(s_chunk_offset, lane_id, scan_offset, scan_count, total_misses);

      if (tid == 0) {
        s_total_misses = total_misses;
      }
    }
    __syncthreads();

    if (is_miss) {
      int miss_offset = s_chunk_offset[chunk_idx] + local_miss_offset;
      int16_t evict_slot = s_lru_slots_out[HOT_BUFFER_SIZE - 1 - miss_offset];
      req_top_k_device_locs[my_token_idx] = req_device_buffer_locs[evict_slot];
      if constexpr (LogicalPlan) {
        miss_slots[bid * plan_stride + miss_offset] = evict_slot;
      } else {
        // Only the copy path needs compacted tokens. Logical plans retain duplicate references.
        s_top_k_tokens[miss_offset] = my_token;
        req_device_buffer_tokens[evict_slot] = my_token;
      }
      if constexpr (RecordMissPlan) {
        miss_src_out[bid * plan_stride + miss_offset] = LogicalPlan ? my_token : req_host_cache_locs[my_token];
        miss_dst_out[bid * plan_stride + miss_offset] = req_device_buffer_locs[evict_slot];
      }
    }
  }
  __syncthreads();

  if constexpr (LogicalPlan) {
    if (duplicate) {
      for (int i = tid; i < NUM_TOP_K_TOKENS; i += BLOCK_SIZE) {
        const int ref = s_top_k_tokens[i];
        if (ref < TOKEN_HIT) req_top_k_device_locs[i] = req_top_k_device_locs[-2 - ref];
      }
    }
  }
  total_misses = s_total_misses;
  if constexpr (RecordMissPlan) {
    if (tid == 0) {
      miss_count_out[bid] = total_misses;
    }
  }
  // Write back LRU order: evictables at front (LRU), hits at back (MRU).
  {
    if constexpr (LogicalPlan) {
      req_lru_slots = next_lru + bid * HOT_BUFFER_SIZE;
    }
    const int total_evictable = HOT_BUFFER_SIZE - s_total_hits;
#ifdef USE_ROCM
    // ROCm: cap writeback threads at 512 for large kernels.
    constexpr int LRU_WRITEBACK_THREADS = (BLOCK_SIZE > 512) ? 512 : BLOCK_SIZE;
    if (tid < LRU_WRITEBACK_THREADS) {
      for (int i = tid; i < HOT_BUFFER_SIZE; i += LRU_WRITEBACK_THREADS) {
        if (i < total_misses) {
          // Place miss slots immediately before hits.
          req_lru_slots[total_evictable - total_misses + i] = s_lru_slots_out[HOT_BUFFER_SIZE - 1 - i];
        } else if (i < total_evictable) {
          // Remaining evictables: truly stale, dest at LRU front
          req_lru_slots[i - total_misses] = s_lru_slots_out[HOT_BUFFER_SIZE - 1 - i];
        } else {
          // Hits: source at forward end, dest at MRU back
          req_lru_slots[i] = s_lru_slots_out[i - total_evictable];
        }
      }
    }
#else
    for (int i = tid; i < HOT_BUFFER_SIZE; i += BLOCK_SIZE) {
      if (i < total_misses) {
        // Place miss slots immediately before hits.
        req_lru_slots[total_evictable - total_misses + i] = s_lru_slots_out[HOT_BUFFER_SIZE - 1 - i];
      } else if (i < total_evictable) {
        // Remaining evictables: truly stale, dest at LRU front
        req_lru_slots[i - total_misses] = s_lru_slots_out[HOT_BUFFER_SIZE - 1 - i];
      } else {
        // Hits: source at forward end, dest at MRU back
        req_lru_slots[i] = s_lru_slots_out[i - total_evictable];
      }
    }
#endif
  }

  // each warp copies one miss directly, can be separated into a new kernel if parallelism is a concern
  if constexpr (!SkipIO) {
    for (int miss_idx = warp_id; miss_idx < total_misses; miss_idx += NUM_WARPS) {
      const int32_t miss_token = s_top_k_tokens[miss_idx];
      const int16_t evict_slot = s_lru_slots_out[HOT_BUFFER_SIZE - 1 - miss_idx];

      const int64_t src_loc = req_host_cache_locs[miss_token];
      const int64_t dst_loc = static_cast<int64_t>(req_device_buffer_locs[evict_slot]);

      copy_miss_item<IsMLA, IsDsv4Layout>(
          lane_id,
          host_base,
          host_cache_v,
          device_buffer_k,
          device_buffer_v,
          src_loc,
          dst_loc,
          item_size_bytes,
          host_row_bytes);
    }
  }
}

template <
    int BLOCK_SIZE,
    int NUM_TOP_K,
    int HOT_BUFFER_SIZE,
    bool IsMLA,
    bool IsDsv4Layout,
    int SPARSE_BLOCK_SIZE,
    bool TopKIsBlocks,
    bool RecordMissPlan,
    bool SkipIO,
    bool PassThroughDeviceLocs,
    bool LateBoundHostBase>
void load_cache_to_device_buffer(
    tvm::ffi::TensorView top_k,
    tvm::ffi::TensorView device_buffer_tokens,
    tvm::ffi::TensorView host_cache_locs,
    tvm::ffi::TensorView device_buffer_locs,
    tvm::ffi::TensorView device_locs,
    tvm::ffi::TensorView host_binding,
    tvm::ffi::TensorView host_cache_k,
    tvm::ffi::TensorView host_cache_v,
    tvm::ffi::TensorView device_buffer_k,
    tvm::ffi::TensorView device_buffer_v,
    tvm::ffi::TensorView top_k_device_locs,
    tvm::ffi::TensorView req_pool_indices,
    tvm::ffi::TensorView seq_lens,
    tvm::ffi::TensorView lru_slots,
    tvm::ffi::TensorView num_real_reqs,
    int64_t page_size,
    int64_t item_size_bytes,
    tvm::ffi::TensorView miss_src_out,
    tvm::ffi::TensorView miss_dst_out,
    tvm::ffi::TensorView miss_count_out) {
  using namespace host;

  constexpr int NUM_TOP_K_TOKENS = NUM_TOP_K * (TopKIsBlocks ? SPARSE_BLOCK_SIZE : 1);
  const int64_t bs = top_k.shape()[0];
  const int64_t host_stride = host_cache_locs.shape()[1];
  // Miss-plan side outputs; 0-dim sentinels when RecordMissPlan is false.
  int64_t* const miss_src_ptr = RecordMissPlan ? static_cast<int64_t*>(miss_src_out.data_ptr()) : nullptr;
  int32_t* const miss_dst_ptr = RecordMissPlan ? static_cast<int32_t*>(miss_dst_out.data_ptr()) : nullptr;
  int32_t* const miss_count_ptr = RecordMissPlan ? static_cast<int32_t*>(miss_count_out.data_ptr()) : nullptr;
  const int64_t plan_stride = RecordMissPlan ? miss_src_out.strides()[0] : 0;
  if (RecordMissPlan && miss_dst_out.strides()[0] != plan_stride) {
    throw std::runtime_error("load_cache_to_device_buffer: miss_src/miss_dst row strides differ");
  }
  // 0-dim sentinel when the caller has no pool source (private-host backing).
  const int32_t* const device_locs_ptr =
      PassThroughDeviceLocs ? static_cast<const int32_t*>(device_locs.data_ptr()) : nullptr;
  const int64_t device_locs_stride = PassThroughDeviceLocs ? device_locs.strides()[0] : 0;
  // 0-dim sentinel when the caller owns its host pool up front.
  const int64_t* const host_binding_arg =
      LateBoundHostBase ? static_cast<const int64_t*>(host_binding.data_ptr()) : nullptr;
  const int64_t buffer_stride_0 = device_buffer_tokens.strides()[0];
  const int64_t lru_slot_stride_0 = lru_slots.strides()[0];
  const int64_t top_k_stride = top_k.strides()[0];
  const int64_t top_k_device_locs_stride = top_k_device_locs.strides()[0];
  const auto kernel_device = top_k.device();
  const auto device = LaunchKernel::resolve_device(kernel_device);
  // A late-bound caller supplies an empty host tensor until HiCache attaches its pool.
  const void* const host_cache_k_ptr = LateBoundHostBase ? nullptr : runtime::get_device_accessible_ptr(host_cache_k);
  const void* const host_cache_v_ptr =
      (IsMLA || host_cache_v.ndim() == 0) ? nullptr : runtime::get_device_accessible_ptr(host_cache_v);

  // Generic lambda: int32/int64 kernel variants are compiled for both
  // seq_lens and req_pool_indices; the correct combo is selected at runtime.
  auto launch = [&](auto kernel_fn, const auto* seq_lens_ptr, const auto* req_pool_indices_ptr) {
    constexpr size_t smem_bytes = SmemLayout<NUM_TOP_K_TOKENS, HOT_BUFFER_SIZE>::BYTES;
#ifndef USE_ROCM
    if constexpr (smem_bytes > 48u * 1024u) {
      /// NOTE: for each launch template, the `kernel_fn` must be unique
      runtime::init_per_device(kernel_device, [=] {  //
        runtime::set_max_dynamic_smem(kernel_fn, smem_bytes);
      });
    }
#endif
    LaunchKernel(bs, BLOCK_SIZE, device, smem_bytes)(
        kernel_fn,
        static_cast<const int32_t*>(top_k.data_ptr()),
        static_cast<int32_t*>(device_buffer_tokens.data_ptr()),
        static_cast<const int64_t*>(host_cache_locs.data_ptr()),
        static_cast<const int32_t*>(device_buffer_locs.data_ptr()),
        device_locs_ptr,
        device_locs_stride,
        host_binding_arg,
        host_cache_k_ptr,
        host_cache_v_ptr,
        device_buffer_k.data_ptr(),
        (IsMLA || device_buffer_v.ndim() == 0) ? (void*)nullptr : device_buffer_v.data_ptr(),
        static_cast<int32_t*>(top_k_device_locs.data_ptr()),
        req_pool_indices_ptr,
        seq_lens_ptr,
        static_cast<int16_t*>(lru_slots.data_ptr()),
        static_cast<const int32_t*>(num_real_reqs.data_ptr()),
        buffer_stride_0,
        host_stride,
        lru_slot_stride_0,
        top_k_stride,
        top_k_device_locs_stride,
        page_size,
        item_size_bytes,
        miss_src_ptr,
        miss_dst_ptr,
        miss_count_ptr,
        plan_stride,
        /*miss_slots=*/nullptr,
        /*next_lru=*/nullptr);
  };

  const auto seq_dtype = seq_lens.dtype();
  const auto rpi_dtype = req_pool_indices.dtype();
  const bool seq_is_i64 = (seq_dtype.code == kDLInt && seq_dtype.bits == 64);
  const bool rpi_is_i64 = (rpi_dtype.code == kDLInt && rpi_dtype.bits == 64);

  if (seq_is_i64 && rpi_is_i64) {
    launch(
        load_cache_to_device_buffer_kernel<
            BLOCK_SIZE,
            NUM_TOP_K,
            HOT_BUFFER_SIZE,
            IsMLA,
            IsDsv4Layout,
            SPARSE_BLOCK_SIZE,
            TopKIsBlocks,
            RecordMissPlan,
            SkipIO,
            PassThroughDeviceLocs,
            LateBoundHostBase,
            int64_t,
            int64_t>,
        static_cast<const int64_t*>(seq_lens.data_ptr()),
        static_cast<const int64_t*>(req_pool_indices.data_ptr()));
  } else if (seq_is_i64 && !rpi_is_i64) {
    launch(
        load_cache_to_device_buffer_kernel<
            BLOCK_SIZE,
            NUM_TOP_K,
            HOT_BUFFER_SIZE,
            IsMLA,
            IsDsv4Layout,
            SPARSE_BLOCK_SIZE,
            TopKIsBlocks,
            RecordMissPlan,
            SkipIO,
            PassThroughDeviceLocs,
            LateBoundHostBase,
            int64_t,
            int32_t>,
        static_cast<const int64_t*>(seq_lens.data_ptr()),
        static_cast<const int32_t*>(req_pool_indices.data_ptr()));
  } else if (!seq_is_i64 && rpi_is_i64) {
    launch(
        load_cache_to_device_buffer_kernel<
            BLOCK_SIZE,
            NUM_TOP_K,
            HOT_BUFFER_SIZE,
            IsMLA,
            IsDsv4Layout,
            SPARSE_BLOCK_SIZE,
            TopKIsBlocks,
            RecordMissPlan,
            SkipIO,
            PassThroughDeviceLocs,
            LateBoundHostBase,
            int32_t,
            int64_t>,
        static_cast<const int32_t*>(seq_lens.data_ptr()),
        static_cast<const int64_t*>(req_pool_indices.data_ptr()));
  } else {
    launch(
        load_cache_to_device_buffer_kernel<
            BLOCK_SIZE,
            NUM_TOP_K,
            HOT_BUFFER_SIZE,
            IsMLA,
            IsDsv4Layout,
            SPARSE_BLOCK_SIZE,
            TopKIsBlocks,
            RecordMissPlan,
            SkipIO,
            PassThroughDeviceLocs,
            LateBoundHostBase,
            int32_t,
            int32_t>,
        static_cast<const int32_t*>(seq_lens.data_ptr()),
        static_cast<const int32_t*>(req_pool_indices.data_ptr()));
  }
}

// TensorMatcher guarantees packed storage except for the two row-strided selections.
struct HiSparseRegion {
  uintptr_t begin, end, width, stride;

  HiSparseRegion(const tvm::ffi::TensorView& view) {
    const auto bytes = view.dtype().bits / 8;
    begin = reinterpret_cast<uintptr_t>(view.data_ptr());
    if (view.ndim() == 2 && view.size(0) > 1) {
      CHECK_HOST(view.stride(0) >= 0) << "Negative HiSparse row stride";
      width = view.size(1) * bytes;
      stride = view.stride(0) * bytes;
      end = begin + (view.size(0) - 1) * stride + width;
      // Collapse packed, overlapping and broadcast rows into one interval.
      if (stride <= width) width = stride = end - begin;
    } else {
      width = stride = view.numel() * bytes;
      end = begin + width;
    }
  }
};

inline bool hisparse_overlaps(HiSparseRegion a, HiSparseRegion b) {
  if (!a.width || !b.width) return false;
  // Skip whole rows when the other view starts in a gap. Packed views need one comparison.
  while (a.begin < b.end && b.begin < a.end) {
    if (a.begin + a.width <= b.begin) {
      a.begin += ((b.begin - a.begin - a.width) / a.stride + 1) * a.stride;
    } else if (b.begin + b.width <= a.begin) {
      b.begin += ((a.begin - b.begin - b.width) / b.stride + 1) * b.stride;
    } else {
      return true;
    }
  }
  return false;
}

inline void
check_hisparse_workspace(std::initializer_list<HiSparseRegion> outputs, std::initializer_list<HiSparseRegion> inputs) {
  for (auto out = outputs.begin(); out != outputs.end(); ++out) {
    for (auto prev = outputs.begin(); prev != out; ++prev) {
      CHECK_HOST(!hisparse_overlaps(*out, *prev)) << "HiSparse outputs overlap";
    }
    for (const auto& input : inputs) {
      CHECK_HOST(!hisparse_overlaps(*out, input)) << "HiSparse output and input overlap";
    }
  }
}

/// Plan logical misses and stage replacement metadata without touching a backing store.
template <int BLOCK_SIZE, int NUM_TOP_K, int HOT_BUFFER_SIZE, int BLOCK_TOKENS, typename SeqT, typename ReqT>
void plan_hisparse_swap_in(
    tvm::ffi::TensorView top_k,
    tvm::ffi::TensorView device_buffer_tokens,
    tvm::ffi::TensorView device_buffer_locs,
    tvm::ffi::TensorView req_pool_indices,
    tvm::ffi::TensorView seq_lens,
    tvm::ffi::TensorView lru_slots,
    tvm::ffi::TensorView num_real_reqs,
    tvm::ffi::TensorView top_k_device_locs,
    tvm::ffi::TensorView miss_rows,
    tvm::ffi::TensorView miss_dst,
    tvm::ffi::TensorView miss_count,
    tvm::ffi::TensorView miss_slots,
    tvm::ffi::TensorView next_lru) {
  using namespace host;
  constexpr int width = NUM_TOP_K * BLOCK_TOKENS;
  static_assert(width > 0 && width <= HOT_BUFFER_SIZE && HOT_BUFFER_SIZE <= 32768);
  static_assert(BLOCK_SIZE % WARP_SIZE == 0 && BLOCK_SIZE >= WARP_SIZE && BLOCK_SIZE <= 1024);

  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();
  auto B = SymbolicSize{"batch"};
  auto R = SymbolicSize{"request slots"};
  auto S = SymbolicSize{"padded buffer size"};
  TensorMatcher({B, NUM_TOP_K}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(device).verify(top_k);
  TensorMatcher({R, S})
      .with_dtype<int32_t>()
      .with_device(device)
      .verify(device_buffer_tokens)
      .verify(device_buffer_locs);
  CHECK_HOST(S.unwrap() > HOT_BUFFER_SIZE) << "HiSparse needs a reserved slot for the newest token";
  TensorMatcher({R, HOT_BUFFER_SIZE}).with_dtype<int16_t>().with_device(device).verify(lru_slots);
  TensorMatcher({B}).with_dtype<ReqT>().with_device(device).verify(req_pool_indices);
  TensorMatcher({B}).with_dtype<SeqT>().with_device(device).verify(seq_lens);
  TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(num_real_reqs);
  TensorMatcher({B, width}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(device).verify(top_k_device_locs);
  CHECK_HOST(top_k_device_locs.stride(0) >= width || B.unwrap() <= 1) << "Overlapping HiSparse output rows";
  TensorMatcher({B, width}).with_dtype<int32_t>().with_device(device).verify(miss_dst);
  TensorMatcher({B, width}).with_dtype<int64_t>().with_device(device).verify(miss_rows);
  TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(miss_count);
  TensorMatcher({B, width}).with_dtype<int16_t>().with_device(device).verify(miss_slots);
  TensorMatcher({B, HOT_BUFFER_SIZE}).with_dtype<int16_t>().with_device(device).verify(next_lru);
  const auto bs = static_cast<uint32_t>(B.unwrap());
  if (bs == 0) {
    return;
  }
  check_hisparse_workspace(
      {top_k_device_locs, miss_rows, miss_dst, miss_count, miss_slots, next_lru},
      {top_k, device_buffer_tokens, device_buffer_locs, req_pool_indices, seq_lens, lru_slots, num_real_reqs});
  constexpr auto smem_bytes = SmemLayout<width, HOT_BUFFER_SIZE>::BYTES;
  auto kernel = load_cache_to_device_buffer_kernel<
      BLOCK_SIZE,
      NUM_TOP_K,
      HOT_BUFFER_SIZE,
      /*IsMLA=*/true,
      /*IsDsv4Layout=*/false,
      BLOCK_TOKENS,
      (BLOCK_TOKENS > 1),
      /*RecordMissPlan=*/true,
      /*SkipIO=*/true,
      /*PassThroughDeviceLocs=*/false,
      /*LateBoundHostBase=*/false,
      SeqT,
      ReqT,
      /*LogicalPlan=*/true>;
#ifndef USE_ROCM
  if constexpr (smem_bytes > 48u * 1024u) {
    runtime::init_per_device(top_k.device(), [=] { runtime::set_max_dynamic_smem(kernel, smem_bytes); });
  }
#endif
  LaunchKernel(bs, BLOCK_SIZE, top_k.device(), smem_bytes)(
      kernel,
      static_cast<const int32_t*>(top_k.data_ptr()),
      static_cast<int32_t*>(device_buffer_tokens.data_ptr()),
      /*host_cache_locs=*/nullptr,
      static_cast<const int32_t*>(device_buffer_locs.data_ptr()),
      /*device_locs=*/nullptr,
      /*device_locs_stride=*/0,
      /*host_binding=*/nullptr,
      /*host_cache_k=*/nullptr,
      /*host_cache_v=*/nullptr,
      /*device_buffer_k=*/nullptr,
      /*device_buffer_v=*/nullptr,
      static_cast<int32_t*>(top_k_device_locs.data_ptr()),
      static_cast<const ReqT*>(req_pool_indices.data_ptr()),
      static_cast<const SeqT*>(seq_lens.data_ptr()),
      static_cast<int16_t*>(lru_slots.data_ptr()),
      static_cast<const int32_t*>(num_real_reqs.data_ptr()),
      S.unwrap(),
      /*host_stride=*/0,
      HOT_BUFFER_SIZE,
      top_k.stride(0),
      top_k_device_locs.stride(0),
      /*page_size=*/1,
      /*item_size_bytes=*/0,
      static_cast<int64_t*>(miss_rows.data_ptr()),
      static_cast<int32_t*>(miss_dst.data_ptr()),
      static_cast<int32_t*>(miss_count.data_ptr()),
      static_cast<int64_t>(width),
      static_cast<int16_t*>(miss_slots.data_ptr()),
      static_cast<int16_t*>(next_lru.data_ptr()));
}

template <typename ReqT>
__global__ void commit_hisparse_swap_in_kernel(
    const ReqT* __restrict__ req_pool_indices,
    const int32_t* __restrict__ num_real_reqs,
    const bool* __restrict__ success,
    const int64_t* __restrict__ miss_rows,
    const int16_t* __restrict__ miss_slots,
    const int32_t* __restrict__ miss_count,
    const int16_t* __restrict__ next_lru,
    int32_t* __restrict__ device_buffer_tokens,
    int16_t* __restrict__ lru_slots,
    int64_t token_stride,
    int64_t hot_buffer_size,
    int64_t width) {
  const int64_t bid = blockIdx.x;
  if (bid >= num_real_reqs[0] || !success[bid]) {
    return;
  }
  const int64_t rid = req_pool_indices[bid];
  for (int i = threadIdx.x; i < miss_count[bid]; i += blockDim.x) {
    const int64_t idx = bid * width + i;
    device_buffer_tokens[rid * token_stride + miss_slots[idx]] = static_cast<int32_t>(miss_rows[idx]);
  }
  for (int i = threadIdx.x; i < hot_buffer_size; i += blockDim.x) {
    lru_slots[rid * hot_buffer_size + i] = next_lru[bid * hot_buffer_size + i];
  }
}

/// Apply a plan only to real batch rows whose KV refill succeeded.
template <typename ReqT>
void commit_hisparse_swap_in(
    tvm::ffi::TensorView req_pool_indices,
    tvm::ffi::TensorView num_real_reqs,
    tvm::ffi::TensorView success,
    tvm::ffi::TensorView miss_rows,
    tvm::ffi::TensorView miss_slots,
    tvm::ffi::TensorView miss_count,
    tvm::ffi::TensorView next_lru,
    tvm::ffi::TensorView device_buffer_tokens,
    tvm::ffi::TensorView lru_slots) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();
  auto B = SymbolicSize{"batch"};
  auto R = SymbolicSize{"request slots"};
  auto W = SymbolicSize{"plan width"};
  auto H = SymbolicSize{"hot buffer size"};
  auto S = SymbolicSize{"padded buffer size"};
  TensorMatcher({B}).with_dtype<ReqT>().with_device(device).verify(req_pool_indices);
  TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(num_real_reqs);
  TensorMatcher({B}).with_dtype(DLDataType{kDLBool, 8, 1}).with_device(device).verify(success);
  TensorMatcher({B, W}).with_dtype<int64_t>().with_device(device).verify(miss_rows);
  TensorMatcher({B, W}).with_dtype<int16_t>().with_device(device).verify(miss_slots);
  TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(miss_count);
  TensorMatcher({B, H}).with_dtype<int16_t>().with_device(device).verify(next_lru);
  TensorMatcher({R, S}).with_dtype<int32_t>().with_device(device).verify(device_buffer_tokens);
  TensorMatcher({R, H}).with_dtype<int16_t>().with_device(device).verify(lru_slots);
  CHECK_HOST(S.unwrap() > H.unwrap() && H.unwrap() >= W.unwrap()) << "Incompatible HiSparse cache and plan widths";
  const auto bs = static_cast<uint32_t>(B.unwrap());
  if (bs == 0) {
    return;
  }
  check_hisparse_workspace(
      {device_buffer_tokens, lru_slots},
      {req_pool_indices, num_real_reqs, success, miss_rows, miss_slots, miss_count, next_lru});
  LaunchKernel(bs, 256, req_pool_indices.device())(
      commit_hisparse_swap_in_kernel<ReqT>,
      static_cast<const ReqT*>(req_pool_indices.data_ptr()),
      static_cast<const int32_t*>(num_real_reqs.data_ptr()),
      static_cast<const bool*>(success.data_ptr()),
      static_cast<const int64_t*>(miss_rows.data_ptr()),
      static_cast<const int16_t*>(miss_slots.data_ptr()),
      static_cast<const int32_t*>(miss_count.data_ptr()),
      static_cast<const int16_t*>(next_lru.data_ptr()),
      static_cast<int32_t*>(device_buffer_tokens.data_ptr()),
      static_cast<int16_t*>(lru_slots.data_ptr()),
      S.unwrap(),
      H.unwrap(),
      W.unwrap());
}

// Copy-only swap-in for shared-index skip layers: replays the anchor's recorded
// miss plan (no hit detection / LRU; the anchor's slot table stays valid). The
// small fixed grid (num_blocks) keeps the SM footprint low while overlapping
// compute on a side stream. SkipIO is the same probe as in the fused kernel.
template <int BLOCK_SIZE, bool IsMLA, bool IsDsv4Layout, bool SkipIO>
__global__ __launch_bounds__(BLOCK_SIZE, 1) void copy_cache_planned_kernel(
    const int64_t* __restrict__ miss_src_locs,
    const int32_t* __restrict__ miss_dst_locs,
    const int32_t* __restrict__ miss_counts,
    const int32_t* __restrict__ num_real_reqs,
    const void* __restrict__ host_cache_k,
    const void* __restrict__ host_cache_v,
    void* __restrict__ device_buffer_k,
    void* __restrict__ device_buffer_v,
    int64_t plan_stride,
    int64_t item_size_bytes) {
  constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
  const int lane_id = threadIdx.x % WARP_SIZE;
  const int warp_global = blockIdx.x * NUM_WARPS + threadIdx.x / WARP_SIZE;
  const int total_warps = gridDim.x * NUM_WARPS;
  const int real = num_real_reqs[0];

  // Warp-sized windows amortize the miss_counts loads; warps then round-robin
  // the flattened (request, miss) space so a large sparse batch spreads over
  // all warps (183us -> 29us at bs=100 with 2 misses/req on H200) while one
  // request's miss burst still uses every warp.
  int start = 0;  // flat index of the current request's first miss
  for (int base = 0; base < real; base += WARP_SIZE) {
    const int r_lane = base + lane_id;
    const int cnt_lane = (r_lane < real) ? miss_counts[r_lane] : 0;
    const int window = (real - base < WARP_SIZE) ? (real - base) : WARP_SIZE;
    for (int j = 0; j < window; ++j) {
      const int cnt = __shfl_sync(FULL_WARP_MASK, cnt_lane, j);
      if (cnt == 0) continue;
      int m0 = (warp_global - start) % total_warps;
      if (m0 < 0) m0 += total_warps;
      const int64_t r = base + j;
      const int64_t* src_row = miss_src_locs + r * plan_stride;
      const int32_t* dst_row = miss_dst_locs + r * plan_stride;
      for (int m = m0; m < cnt; m += total_warps) {
        // Timing probe: the plan is still walked; only the bytes stay put.
        if constexpr (SkipIO) continue;
        copy_miss_item<IsMLA, IsDsv4Layout>(
            lane_id,
            host_cache_k,
            host_cache_v,
            device_buffer_k,
            device_buffer_v,
            src_row[m],
            static_cast<int64_t>(dst_row[m]),
            item_size_bytes,
            /*host_row_bytes=*/item_size_bytes);
      }
      start += cnt;
    }
  }
}

template <int BLOCK_SIZE, bool IsMLA, bool IsDsv4Layout, bool SkipIO>
void copy_cache_planned(
    tvm::ffi::TensorView miss_src_locs,
    tvm::ffi::TensorView miss_dst_locs,
    tvm::ffi::TensorView miss_counts,
    tvm::ffi::TensorView num_real_reqs,
    tvm::ffi::TensorView host_cache_k,
    tvm::ffi::TensorView host_cache_v,
    tvm::ffi::TensorView device_buffer_k,
    tvm::ffi::TensorView device_buffer_v,
    int64_t num_blocks,
    int64_t item_size_bytes) {
  using namespace host;
  const int64_t plan_stride = miss_src_locs.strides()[0];
  if (miss_dst_locs.strides()[0] != plan_stride) {
    throw std::runtime_error("copy_cache_planned: miss_src/miss_dst row strides differ");
  }
  const auto kernel_device = miss_src_locs.device();
  const auto device = LaunchKernel::resolve_device(kernel_device);
  const void* const host_cache_k_ptr = runtime::get_device_accessible_ptr(host_cache_k);
  const void* const host_cache_v_ptr =
      (IsMLA || host_cache_v.ndim() == 0) ? nullptr : runtime::get_device_accessible_ptr(host_cache_v);
  LaunchKernel(num_blocks, BLOCK_SIZE, device)(
      copy_cache_planned_kernel<BLOCK_SIZE, IsMLA, IsDsv4Layout, SkipIO>,
      static_cast<const int64_t*>(miss_src_locs.data_ptr()),
      static_cast<const int32_t*>(miss_dst_locs.data_ptr()),
      static_cast<const int32_t*>(miss_counts.data_ptr()),
      static_cast<const int32_t*>(num_real_reqs.data_ptr()),
      host_cache_k_ptr,
      host_cache_v_ptr,
      device_buffer_k.data_ptr(),
      (IsMLA || device_buffer_v.ndim() == 0) ? (void*)nullptr : device_buffer_v.data_ptr(),
      plan_stride,
      item_size_bytes);
}

}  // namespace sglang
