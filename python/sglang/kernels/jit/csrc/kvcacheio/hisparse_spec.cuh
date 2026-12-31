#pragma once

// Multi-step speculative HiSparse cache-management kernels.
// DSv4 cache transfer remains in hisparse.cuh.

#include <sgl_kernel/once.h>    // host::init_once
#include <sgl_kernel/tensor.h>  // TensorMatcher and symbolic tensor validation
#include <sgl_kernel/utils.h>   // CHECK_HOST and host utilities

#include <sgl_kernel/runtime.cuh>  // get_device_accessible_ptr
#include <sgl_kernel/utils.cuh>    // LaunchKernel and PDL helpers

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <algorithm>
#include <stddef.h>
#include <stdint.h>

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
constexpr int64_t HASH_DELETED = -2;
constexpr int32_t COMPACT_APPROX_CLAIM_FLAG = int32_t{1} << 29;
constexpr int32_t COMPACT_APPROX_ADMIT_FLAG = int32_t{1} << 30;
constexpr int32_t APPROX_ADMISSION_STEPS = 1;
constexpr int32_t CLOCK_VICTIM_SAMPLES = 6;
constexpr uint32_t HASH_DEGRADED_FLAG = uint32_t{1} << 31;
constexpr uint32_t SCRATCH_EPOCH_MASK = HASH_DEGRADED_FLAG - 1;

struct SpecCacheState {
  int64_t* __restrict__ hash_primary;
  int64_t* __restrict__ hash_secondary;
  int32_t* __restrict__ ring_state;
  int32_t* __restrict__ ref_epochs;
  int64_t hash_stride;
  int64_t hash_size;
  int64_t ref_epoch_stride;
};

struct SpecMissWorkspace {
  int32_t* __restrict__ locs;
  int32_t* __restrict__ metadata;
  int32_t* __restrict__ counters;
  int64_t loc_stride;
  int64_t metadata_stride;
  int64_t counter_capacity;
};

constexpr int32_t ceil_log2_constexpr(int32_t value) {
  int32_t bits = 0;
  int32_t capacity = 1;
  while (capacity < value) {
    capacity <<= 1;
    ++bits;
  }
  return bits;
}

// Compact miss entries keep the scratch-union hash position in the low bits,
// below the approximate-admission flags; the table spans WORKSPACE_CAPACITY slots.
template <int64_t TABLE_SLOTS>
struct CompactHashPosition {
  static constexpr int32_t MASK = (int32_t{1} << ceil_log2_constexpr(static_cast<int32_t>(TABLE_SLOTS))) - 1;
  static_assert(MASK < COMPACT_APPROX_CLAIM_FLAG, "compact hash positions overlap the admission flags.");
};

template <int32_t HOT_BUFFER_SIZE>
struct PackedRingState {
  static constexpr int32_t CURSOR_BITS = ceil_log2_constexpr(HOT_BUFFER_SIZE);
  static constexpr int32_t EPOCH_BITS = 32 - CURSOR_BITS < 23 ? 32 - CURSOR_BITS : 23;
  static constexpr uint32_t CURSOR_MASK = (uint32_t{1} << CURSOR_BITS) - 1;
  static constexpr uint32_t EPOCH_MASK = (uint32_t{1} << EPOCH_BITS) - 1;

  static_assert(HOT_BUFFER_SIZE > 1, "speculative hot buffer must contain at least two slots.");
  static_assert(CURSOR_BITS <= 15, "speculative CLOCK cursor requires hot_buffer_size <= 32768.");

  __device__ static int32_t next_epoch(int32_t packed_state) {
    int32_t epoch = static_cast<int32_t>((static_cast<uint32_t>(packed_state) >> CURSOR_BITS) + 1) & EPOCH_MASK;
    return epoch == 0 ? 1 : epoch;
  }

  __device__ static int32_t cursor(int32_t packed_state) {
    return static_cast<int32_t>(static_cast<uint32_t>(packed_state) & CURSOR_MASK) % HOT_BUFFER_SIZE;
  }

  __device__ static int32_t pack(int32_t epoch, int32_t cursor) {
    return static_cast<int32_t>(
        (static_cast<uint32_t>(epoch) << CURSOR_BITS) | (static_cast<uint32_t>(cursor) & CURSOR_MASK));
  }
};

template <int32_t HOT_BUFFER_SIZE>
struct PackedRingEntry {
  static constexpr int64_t TOKEN_CAPACITY = int64_t{1} << 31;

  // Keep the token in the low word so the common lookup path can compare it
  // without a 64-bit shift; the slot is decoded only after a token match.
  __device__ static int64_t pack(int32_t token, int32_t slot) {
    return static_cast<int64_t>(
        (static_cast<uint64_t>(static_cast<uint32_t>(slot)) << 32) | static_cast<uint32_t>(token));
  }

  __device__ static int32_t token(int64_t packed) {
    return static_cast<int32_t>(static_cast<uint32_t>(packed));
  }

  __device__ static int32_t slot(int64_t packed) {
    return static_cast<int32_t>(static_cast<uint64_t>(packed) >> 32);
  }
};

__device__ __forceinline__ int64_t atomic_cas_i64(int64_t* address, int64_t expected, int64_t desired) {
  return static_cast<int64_t>(atomicCAS(
      reinterpret_cast<unsigned long long*>(address),
      static_cast<unsigned long long>(expected),
      static_cast<unsigned long long>(desired)));
}

__device__ __forceinline__ int64_t atomic_exch_i64(int64_t* address, int64_t value) {
  return static_cast<int64_t>(
      atomicExch(reinterpret_cast<unsigned long long*>(address), static_cast<unsigned long long>(value)));
}

// Knuth multiplicative hash for open-addressing table of size hash_size.
__device__ __forceinline__ int hash_slot(int32_t key, int hash_size) {
  const uint32_t size = static_cast<uint32_t>(hash_size);
  const uint32_t hash = static_cast<uint32_t>(key) * 2654435761u;
  return static_cast<int>((size & (size - 1)) == 0 ? hash & (size - 1) : hash % size);
}

__device__ __forceinline__ int next_hash_slot(int slot, int hash_size) {
  const uint32_t size = static_cast<uint32_t>(hash_size);
  const uint32_t next = static_cast<uint32_t>(slot + 1);
  return static_cast<int>((size & (size - 1)) == 0 ? next & (size - 1) : next % size);
}

__device__ __forceinline__ int ring_hash_slot(int32_t key, int64_t hash_size) {
  return static_cast<int>((static_cast<uint32_t>(key) * 2654435761u) & static_cast<uint32_t>(hash_size - 1));
}

__device__ __forceinline__ int ring_hash_slot_secondary(int32_t key, int64_t hash_size) {
  uint32_t hash = static_cast<uint32_t>(key);
  hash ^= hash >> 16;
  hash *= 0x7FEB352Du;
  hash ^= hash >> 15;
  hash *= 0x846CA68Bu;
  hash ^= hash >> 16;
  return static_cast<int>(hash & static_cast<uint32_t>(hash_size - 1));
}

__device__ __forceinline__ bool mark_cache_epoch(int32_t* __restrict__ cache_ref, int32_t cache_epoch) {
  return atomicExch(cache_ref, cache_epoch) != cache_epoch;
}

__device__ __forceinline__ int32_t scratch_union_lookup(
    const unsigned long long* __restrict__ table,
    const unsigned long long* __restrict__ indices,
    int32_t table_size,
    uint32_t scratch_epoch,
    int32_t token) {
  int32_t hash_pos = hash_slot(token, table_size);
  for (int32_t attempt = 0; attempt < table_size; ++attempt) {
    const auto packed = table[hash_pos];
    if (static_cast<uint32_t>(packed >> 32) != scratch_epoch) {
      return -1;
    }
    if (static_cast<int32_t>(static_cast<uint32_t>(packed)) == token) {
      const auto index_entry = indices[hash_pos];
      return static_cast<uint32_t>(index_entry >> 32) == scratch_epoch
                 ? static_cast<int32_t>(static_cast<uint32_t>(index_entry))
                 : -1;
    }
    hash_pos = next_hash_slot(hash_pos, table_size);
  }
  return -1;
}

template <int HOT_BUFFER_SIZE>
__device__ __forceinline__ int32_t ring_hash_lookup(
    const int64_t* __restrict__ keys,
    const int64_t* __restrict__ vals,
    int64_t hash_size,
    int32_t token,
    const int32_t* __restrict__ req_device_buffer_tokens,
    bool hash_degraded) {
  if (token < 0) {
    return -1;
  }
  using Entry = PackedRingEntry<HOT_BUFFER_SIZE>;
  const int64_t primary = keys[ring_hash_slot(token, hash_size)];
  if (primary >= 0 && Entry::token(primary) == token) {
    const int32_t slot = Entry::slot(primary);
    if (slot < HOT_BUFFER_SIZE && req_device_buffer_tokens[slot] == token) {
      return slot;
    }
  }
  const int64_t secondary = vals[ring_hash_slot_secondary(token, hash_size)];
  if (secondary >= 0 && Entry::token(secondary) == token) {
    const int32_t slot = Entry::slot(secondary);
    if (slot < HOT_BUFFER_SIZE && req_device_buffer_tokens[slot] == token) {
      return slot;
    }
  }
  if (hash_degraded) {
    for (int32_t slot = 0; slot < HOT_BUFFER_SIZE; ++slot) {
      if (req_device_buffer_tokens[slot] == token) {
        return slot;
      }
    }
  }
  return -1;
}

template <int HOT_BUFFER_SIZE>
__device__ __forceinline__ int32_t hot_cache_lookup(
    const int64_t* __restrict__ keys,
    const int64_t* __restrict__ vals,
    int64_t hash_size,
    int32_t token,
    const int32_t* __restrict__ req_device_buffer_tokens,
    bool hash_degraded) {
  if (token >= 0 && token < HOT_BUFFER_SIZE && req_device_buffer_tokens[token] == token) {
    return token;
  }
  return ring_hash_lookup<HOT_BUFFER_SIZE>(keys, vals, hash_size, token, req_device_buffer_tokens, hash_degraded);
}

template <int HOT_BUFFER_SIZE>
__device__ __forceinline__ int32_t ring_hash_insert_atomic(
    int64_t* __restrict__ keys, int64_t* __restrict__ vals, int64_t hash_size, int32_t token, int32_t buf_slot) {
  if (token < 0) {
    return -1;
  }
  using Entry = PackedRingEntry<HOT_BUFFER_SIZE>;
  const int64_t packed = Entry::pack(token, buf_slot);
  const int32_t primary_slot = ring_hash_slot(token, hash_size);
  const int32_t secondary_slot = ring_hash_slot_secondary(token, hash_size);
  int64_t old = keys[primary_slot];
  if (old >= 0 && Entry::token(old) == token) {
    atomic_exch_i64(keys + primary_slot, packed);
    return primary_slot;
  }
  if (old < 0 && atomic_cas_i64(keys + primary_slot, old, packed) == old) {
    return primary_slot;
  }
  old = vals[secondary_slot];
  if (old >= 0 && Entry::token(old) == token) {
    atomic_exch_i64(vals + secondary_slot, packed);
    return secondary_slot;
  }
  if (old < 0 && atomic_cas_i64(vals + secondary_slot, old, packed) == old) {
    return secondary_slot;
  }

  int64_t current = packed;
  bool use_secondary = false;
  for (int32_t kick = 0; kick < 64; ++kick) {
    const int32_t current_token = Entry::token(current);
    int64_t* table = use_secondary ? vals : keys;
    const int32_t slot =
        use_secondary ? ring_hash_slot_secondary(current_token, hash_size) : ring_hash_slot(current_token, hash_size);
    const int64_t displaced = atomic_exch_i64(table + slot, current);
    if (displaced < 0 || Entry::token(displaced) == current_token) {
      return slot;
    }
    current = displaced;
    use_secondary = !use_secondary;
  }
  return -1;
}

template <int HOT_BUFFER_SIZE>
__device__ __forceinline__ void ring_hash_erase_atomic(
    int64_t* __restrict__ keys, int64_t* __restrict__ vals, int64_t hash_size, int32_t token, int32_t buf_slot) {
  if (token < 0) {
    return;
  }
  using Entry = PackedRingEntry<HOT_BUFFER_SIZE>;
  const int64_t expected = Entry::pack(token, buf_slot);
  const int32_t primary_slot = ring_hash_slot(token, hash_size);
  if (atomic_cas_i64(keys + primary_slot, expected, HASH_DELETED) == expected) {
    return;
  }
  const int32_t secondary_slot = ring_hash_slot_secondary(token, hash_size);
  atomic_cas_i64(vals + secondary_slot, expected, HASH_DELETED);
}

#ifdef USE_ROCM
template <int ITEM_SIZE_BYTES>
__device__ __forceinline__ void
transfer_item_warp(int32_t lane_id, const void* __restrict__ src_addr, void* __restrict__ dst_addr) {
  const auto src = static_cast<const char*>(src_addr);
  auto dst = static_cast<char*>(dst_addr);

  constexpr int64_t word_count = ITEM_SIZE_BYTES / static_cast<int64_t>(sizeof(uint64_t));
  const auto src_words = reinterpret_cast<const uint64_t*>(src);
  auto dst_words = reinterpret_cast<uint64_t*>(dst);
  for (int64_t i = lane_id; i < word_count; i += WARP_SIZE) {
    dst_words[i] = src_words[i];
  }

  constexpr int64_t tail_start = word_count * static_cast<int64_t>(sizeof(uint64_t));
  for (int64_t i = tail_start + lane_id; i < ITEM_SIZE_BYTES; i += WARP_SIZE) {
    dst[i] = src[i];
  }
}

#else
template <int ITEM_SIZE_BYTES>
__device__ __forceinline__ void transfer_item_warp(int32_t lane_id, const void* src_addr, void* dst_addr) {
  // Issue the 512B body and 64B edge loads before either store so both host
  // reads can remain in flight. Rows alternate between 0B and 64B offsets in
  // a 128B transaction, so place the body on the aligned side of each row.
  if constexpr (ITEM_SIZE_BYTES == 576) {
    const auto src = static_cast<const char*>(src_addr);
    auto dst = static_cast<char*>(dst_addr);
    const bool edge_first = (reinterpret_cast<uintptr_t>(src_addr) & 127u) == 64u;
    const int32_t body_offset = edge_first ? 64 : 0;
    const int32_t edge_offset = edge_first ? 0 : 512;
    uint64_t body_lo, body_hi;
    uint64_t edge_lo, edge_hi;
    const auto body_src = reinterpret_cast<const uint64_t*>(src + body_offset + lane_id * 16);
    auto body_dst = reinterpret_cast<uint64_t*>(dst + body_offset + lane_id * 16);
    asm volatile("ld.global.nc.v2.b64 {%0,%1},[%2];" : "=l"(body_lo), "=l"(body_hi) : "l"(body_src) : "memory");
    if (lane_id < 4) {
      const auto edge_src = reinterpret_cast<const uint64_t*>(src + edge_offset + lane_id * 16);
      asm volatile("ld.global.nc.v2.b64 {%0,%1},[%2];" : "=l"(edge_lo), "=l"(edge_hi) : "l"(edge_src) : "memory");
    }
    asm volatile("st.global.cg.v2.b64 [%0],{%1,%2};" ::"l"(body_dst), "l"(body_lo), "l"(body_hi) : "memory");
    if (lane_id < 4) {
      auto edge_dst = reinterpret_cast<uint64_t*>(dst + edge_offset + lane_id * 16);
      asm volatile("st.global.cg.v2.b64 [%0],{%1,%2};" ::"l"(edge_dst), "l"(edge_lo), "l"(edge_hi) : "memory");
    }
    return;
  }

  // 128-bit bulk transfer via paired 64-bit loads (avoids alignment issues with uint4)
  constexpr int total_pairs = ITEM_SIZE_BYTES / 16;  // number of 16-byte chunks
  {
    const uint64_t* __restrict__ src = static_cast<const uint64_t*>(src_addr);
    uint64_t* __restrict__ dst = static_cast<uint64_t*>(dst_addr);
    for (int j = lane_id; j < total_pairs; j += WARP_SIZE) {
      uint64_t lo, hi;
      const uint64_t* s = src + j * 2;
      asm volatile("ld.global.nc.v2.b64 {%0,%1},[%2];" : "=l"(lo), "=l"(hi) : "l"(s) : "memory");
      uint64_t* d = dst + j * 2;
      asm volatile("st.global.cg.v2.b64 [%0],{%1,%2};" ::"l"(d), "l"(lo), "l"(hi) : "memory");
    }
  }

  // Tail: 64-bit for remaining 8-byte chunk (if item_size not multiple of 16)
  constexpr int tail_8B = (ITEM_SIZE_BYTES - total_pairs * 16) / 8;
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

__device__ __forceinline__ int first_set_lane(BallotMask mask) {
#ifdef USE_ROCM
  // uint64_t (unsigned long) converts equally to HIP's __ffsll overloads
  // (unsigned long long) and (long long); pin the call to the unsigned one.
  return __ffsll(static_cast<unsigned long long>(mask)) - 1;
#else
  return __ffs(mask) - 1;
#endif
}

template <int HOT_BUFFER_SIZE>
__device__ __forceinline__ bool try_get_extra_page_device_loc(
    int32_t token_idx,
    int64_t seq_len,
    const int32_t* __restrict__ req_device_buffer_tokens,
    const int32_t* __restrict__ req_device_buffer_locs,
    int64_t page_size,
    int32_t* __restrict__ out_loc) {
  int64_t slot = -1;
  if (static_cast<int64_t>(token_idx) >= seq_len - page_size) {
    if (page_size == 4) {
      const int4 page_tokens = *reinterpret_cast<const int4*>(req_device_buffer_tokens + HOT_BUFFER_SIZE);
      if (page_tokens.x == token_idx) {
        slot = HOT_BUFFER_SIZE;
      } else if (page_tokens.y == token_idx) {
        slot = HOT_BUFFER_SIZE + 1;
      } else if (page_tokens.z == token_idx) {
        slot = HOT_BUFFER_SIZE + 2;
      } else if (page_tokens.w == token_idx) {
        slot = HOT_BUFFER_SIZE + 3;
      }
    } else {
      for (int64_t candidate_slot = HOT_BUFFER_SIZE; candidate_slot < HOT_BUFFER_SIZE + page_size; candidate_slot++) {
        if (req_device_buffer_tokens[candidate_slot] == token_idx) {
          slot = candidate_slot;
          break;
        }
      }
    }
  }

  if (slot < HOT_BUFFER_SIZE || slot >= HOT_BUFFER_SIZE + page_size) {
    return false;
  }
  const int32_t loc = req_device_buffer_locs[slot];
  if (loc < 0) {
    return false;
  }
  *out_loc = loc;
  return true;
}

// One block per request: resolve every lookup, claim unique misses, and snapshot
// the copy plan. Commit installs the hot-buffer directory afterwards.
constexpr int kSpecProbeThreads = 1024;
constexpr int kSpecProbeItems = 8;

__device__ __forceinline__ uint64_t spec_min_u64(uint64_t a, uint64_t b) {
  return a < b ? a : b;
}

__device__ __forceinline__ uint64_t spec_max_u64(uint64_t a, uint64_t b) {
  return a > b ? a : b;
}

// Miss claims stay out of the hit-path register budget. Hits are an identity load.
template <bool RecordMissPlan, int WORKSPACE_CAPACITY>
__device__ __noinline__ int32_t spec_claim_miss(
    int32_t token,
    int64_t src_loc,
    unsigned long long* __restrict__ scratch_table,
    unsigned long long* __restrict__ scratch_indices,
    int32_t* __restrict__ compact_hash_positions,
    int32_t* __restrict__ work_count,
    int32_t* __restrict__ scratch_locs,
    int32_t loc_stride,
    int32_t scratch_epoch,
    int64_t* __restrict__ miss_src_out,
    int32_t* __restrict__ miss_dst_out,
    int bid,
    int64_t plan_stride) {
  int32_t loc = -1;
  if (src_loc < 0) {
    return loc;
  }
  int32_t hash_pos = hash_slot(token, WORKSPACE_CAPACITY);
  const auto epoch_bits = static_cast<unsigned long long>(static_cast<uint32_t>(scratch_epoch)) << 32;
  const auto token_bits = static_cast<uint32_t>(token);
  const auto packed = epoch_bits | token_bits;
  for (int64_t attempt = 0; attempt < WORKSPACE_CAPACITY; ++attempt) {
    auto old = atomicCAS(scratch_table + hash_pos, 0ull, 0ull);
    if (static_cast<uint32_t>(old >> 32) != static_cast<uint32_t>(scratch_epoch)) {
      const auto claimed = atomicCAS(scratch_table + hash_pos, old, packed);
      if (claimed == old) {
        const int32_t unique_idx = atomicAdd(work_count, 1);
        compact_hash_positions[unique_idx] = hash_pos;
        __threadfence();
        atomicExch(scratch_indices + hash_pos, epoch_bits | static_cast<uint32_t>(unique_idx));
        if (unique_idx < loc_stride) {
          loc = scratch_locs[unique_idx];
          if constexpr (RecordMissPlan) {
            if (loc >= 0) {
              miss_src_out[bid * plan_stride + unique_idx] = src_loc;
              miss_dst_out[bid * plan_stride + unique_idx] = loc;
            }
          }
        }
        break;
      }
      // A lost CAS already returned the winner. Reprobing this slot
      // can exhaust the probe budget before visiting the last slot.
      old = claimed;
    }
    if (static_cast<uint32_t>(old) == token_bits) {
      auto index_entry = atomicCAS(scratch_indices + hash_pos, 0ull, 0ull);
      while (static_cast<uint32_t>(index_entry >> 32) != static_cast<uint32_t>(scratch_epoch)) {
        index_entry = atomicCAS(scratch_indices + hash_pos, 0ull, 0ull);
      }
      const int32_t unique_idx = static_cast<int32_t>(static_cast<uint32_t>(index_entry));
      if (unique_idx < loc_stride) {
        loc = scratch_locs[unique_idx];
      }
      break;
    }
    hash_pos = next_hash_slot(hash_pos, WORKSPACE_CAPACITY);
  }
  return loc;
}
template <
    int BLOCK_SIZE,
    int NUM_TOP_K,
    int HOT_BUFFER_SIZE,
    int ITEM_SIZE_BYTES,
    int NUM_STEPS,
    bool RecordMissPlan,
    bool PassThroughDeviceLocs,
    bool LateBoundHostBase,
    int WORKSPACE_CAPACITY>
__global__ void __launch_bounds__(kSpecProbeThreads, 1) load_cache_to_device_buffer_spec_gather_kernel(
    const int32_t* __restrict__ top_k_tokens,
    int32_t* __restrict__ device_buffer_tokens,
    const int64_t* __restrict__ host_cache_locs,
    int32_t* __restrict__ device_buffer_locs,
    const void* __restrict__ host_cache_k,
    void* __restrict__ device_buffer_k,
    int32_t* __restrict__ top_k_device_locs,
    const int64_t* __restrict__ req_pool_indices,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ device_locs,
    int64_t device_locs_stride,
    const int64_t* __restrict__ host_binding,
    SpecCacheState cache_state,
    SpecMissWorkspace miss_workspace,
    const int32_t* __restrict__ num_real_reqs,
    int64_t* __restrict__ miss_src_out,
    int32_t* __restrict__ miss_dst_out,
    int32_t* __restrict__ miss_count_out,
    int64_t buffer_stride_0,
    int64_t host_stride,
    int64_t top_k_tokens_stride,
    int64_t top_k_device_locs_stride,
    int64_t plan_stride,
    int64_t page_size,
    int64_t* __restrict__ raw_src,
    int32_t* __restrict__ raw_dst,
    int32_t* __restrict__ req_count,
    uint64_t* __restrict__ global_min,
    uint64_t* __restrict__ global_max,
    int plan_capacity,
    int hash_mask) {
  __shared__ int snap_count;
  __shared__ int visible_misses;
  __shared__ uint64_t red_lo[32];
  __shared__ uint64_t red_hi[32];
  const int bid = blockIdx.x;
  const int tid = threadIdx.x;
  constexpr int64_t total_occurrences = NUM_STEPS * NUM_TOP_K;
  int32_t* req_top_k_device_locs = top_k_device_locs + bid * top_k_device_locs_stride;
  if (bid >= num_real_reqs[0]) {
    if (tid == 0) {
      req_count[bid] = 0;
      if constexpr (RecordMissPlan) {
        miss_count_out[bid] = 0;
      }
    }
    for (int64_t i = tid; i < total_occurrences; i += blockDim.x) {
      req_top_k_device_locs[i] = PassThroughDeviceLocs ? -1 : 0;
    }
    return;
  }

  const int64_t rid = req_pool_indices[bid];
  const int64_t buffer_offset = rid * buffer_stride_0;

  int32_t* req_device_buffer_tokens = device_buffer_tokens + buffer_offset;
  int32_t* req_device_buffer_locs = device_buffer_locs + buffer_offset;
  const int64_t* req_host_cache_locs = host_cache_locs + rid * host_stride;
  const char* host_base = static_cast<const char*>(host_cache_k);
  int64_t host_row_bytes = ITEM_SIZE_BYTES;
  if constexpr (LateBoundHostBase) {
    host_base = reinterpret_cast<const char*>(host_binding[0]);
    host_row_bytes = host_binding[1];
  }
  int64_t* req_ring_hash_keys = cache_state.hash_primary + rid * cache_state.hash_stride;
  int64_t* req_ring_hash_vals = cache_state.hash_secondary + rid * cache_state.hash_stride;
  int32_t* req_cache_ref_bits = cache_state.ref_epochs + rid * cache_state.ref_epoch_stride;
  int32_t* req_scratch_locs = miss_workspace.locs + rid * miss_workspace.loc_stride;
  int32_t* req_scratch_tokens = miss_workspace.metadata + rid * miss_workspace.metadata_stride;
  auto* req_scratch_table = reinterpret_cast<unsigned long long*>(req_scratch_tokens);
  auto* req_scratch_indices = req_scratch_table + WORKSPACE_CAPACITY;
  int32_t* req_compact_hash_positions = req_scratch_tokens + 4 * WORKSPACE_CAPACITY;
  int32_t* req_work_count = miss_workspace.counters + miss_workspace.counter_capacity + rid;
  int32_t* req_union_hit_count = miss_workspace.counters + 2 * miss_workspace.counter_capacity + rid;
  int32_t* req_scratch_generation = miss_workspace.counters + 3 * miss_workspace.counter_capacity + rid;
  using RingState = PackedRingState<HOT_BUFFER_SIZE>;
  const int32_t cache_epoch = RingState::next_epoch(cache_state.ring_state[rid]);
  const uint32_t packed_scratch_generation = static_cast<uint32_t>(*req_scratch_generation);
  const bool hash_degraded = (packed_scratch_generation & HASH_DEGRADED_FLAG) != 0;
  uint32_t next_scratch_epoch = (packed_scratch_generation & SCRATCH_EPOCH_MASK) + 1;
  next_scratch_epoch = next_scratch_epoch > SCRATCH_EPOCH_MASK ? 1 : next_scratch_epoch;
  const int32_t scratch_epoch = static_cast<int32_t>(next_scratch_epoch);
  const int32_t* req_top_k_tokens = top_k_tokens + bid * top_k_tokens_stride;

  int32_t seq_cache[NUM_STEPS];
#pragma unroll
  for (int step = 0; step < NUM_STEPS; ++step) {
    seq_cache[step] = seq_lens[bid * NUM_STEPS + step];
  }

  // One pass of eight independent lookups per thread, matching DSA ProbeKernel's tile.
  for (int64_t base = tid; base < total_occurrences; base += static_cast<int64_t>(blockDim.x) * kSpecProbeItems) {
    int32_t tokens[kSpecProbeItems];
    int32_t locs[kSpecProbeItems];
    int32_t cache_slots[kSpecProbeItems];
    int32_t resident[kSpecProbeItems];
    bool needs[kSpecProbeItems];
#pragma unroll
    for (int j = 0; j < kSpecProbeItems; ++j) {
      const int64_t occ = base + static_cast<int64_t>(j) * blockDim.x;
      tokens[j] = -1;
      locs[j] = -1;
      cache_slots[j] = -1;
      needs[j] = false;
      if (occ >= total_occurrences) {
        continue;
      }
      const int32_t token = req_top_k_tokens[occ];
      tokens[j] = token;
      const int step = static_cast<int>(occ / NUM_TOP_K);
      const int32_t seq_len = seq_cache[step];
      if (token < 0 || token >= seq_len) {
        continue;
      }
      int32_t direct_loc = -1;
      if constexpr (PassThroughDeviceLocs) {
        direct_loc = device_locs[rid * device_locs_stride + token];
        if (direct_loc >= 0) {
          locs[j] = direct_loc;
        } else {
          needs[j] = true;
        }
      } else if (!try_get_extra_page_device_loc<HOT_BUFFER_SIZE>(
                     token, seq_len, req_device_buffer_tokens, req_device_buffer_locs, page_size, &direct_loc)) {
        needs[j] = true;
      } else {
        locs[j] = direct_loc;
      }
    }
#pragma unroll
    for (int j = 0; j < kSpecProbeItems; ++j) {
      resident[j] = -1;
      if (needs[j] && !hash_degraded && tokens[j] >= 0 && tokens[j] < HOT_BUFFER_SIZE) {
        resident[j] = __ldg(req_device_buffer_tokens + tokens[j]);
      }
    }
#pragma unroll
    for (int j = 0; j < kSpecProbeItems; ++j) {
      if (!needs[j]) {
        continue;
      }
      const int32_t token = tokens[j];
      if (!hash_degraded && token >= 0 && token < HOT_BUFFER_SIZE && resident[j] == token) {
        cache_slots[j] = token;
        locs[j] = __ldg(req_device_buffer_locs + token);
        continue;
      }
      const int32_t cache_slot = ring_hash_lookup<HOT_BUFFER_SIZE>(
          req_ring_hash_keys,
          req_ring_hash_vals,
          cache_state.hash_size,
          token,
          req_device_buffer_tokens,
          hash_degraded);
      if (cache_slot >= 0) {
        cache_slots[j] = cache_slot;
        locs[j] = req_device_buffer_locs[cache_slot];
        continue;
      }
      locs[j] = spec_claim_miss<RecordMissPlan, WORKSPACE_CAPACITY>(
          token,
          req_host_cache_locs[token],
          req_scratch_table,
          req_scratch_indices,
          req_compact_hash_positions,
          req_work_count,
          req_scratch_locs,
          static_cast<int32_t>(miss_workspace.loc_stride),
          scratch_epoch,
          miss_src_out,
          miss_dst_out,
          bid,
          plan_stride);
    }
#pragma unroll
    for (int j = 0; j < kSpecProbeItems; ++j) {
      const int64_t occ = base + static_cast<int64_t>(j) * blockDim.x;
      if (occ >= total_occurrences) {
        continue;
      }
      if (cache_slots[j] >= 0) {
        if (mark_cache_epoch(req_cache_ref_bits + cache_slots[j], cache_epoch)) {
          atomicAdd(req_union_hit_count, 1);
        }
      }
      req_top_k_device_locs[occ] = locs[j];
    }
  }

  // Claims and ref bits must be visible before the plan snapshot and the directory update.
  __syncthreads();
  if (tid == 0) {
    snap_count = 0;
    visible_misses = *req_work_count;
  }
  __syncthreads();
  uint64_t lo = ~uint64_t{0};
  uint64_t hi = 0;
  const int limit = visible_misses < static_cast<int>(miss_workspace.loc_stride)
                        ? visible_misses
                        : static_cast<int>(miss_workspace.loc_stride);
  for (int i = tid; i < limit; i += static_cast<int>(blockDim.x)) {
    const int32_t hash_pos = req_compact_hash_positions[i] & hash_mask;
    const unsigned long long packed = req_scratch_table[hash_pos];
    if (static_cast<uint32_t>(packed >> 32) != static_cast<uint32_t>(scratch_epoch)) {
      continue;
    }
    const int64_t src = req_host_cache_locs[static_cast<uint32_t>(packed)];
    const int32_t dst = req_scratch_locs[i];
    if (src < 0 || dst < 0) {
      continue;
    }
    const int slot = atomicAdd(&snap_count, 1);
    raw_src[static_cast<int64_t>(bid) * plan_capacity + slot] = src;
    raw_dst[static_cast<int64_t>(bid) * plan_capacity + slot] = dst;
    const uint64_t src_u = static_cast<uint64_t>(src);
    lo = spec_min_u64(lo, src_u);
    hi = spec_max_u64(hi, src_u);
  }
  for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
    lo = spec_min_u64(lo, __shfl_xor_sync(FULL_WARP_MASK, lo, offset));
    hi = spec_max_u64(hi, __shfl_xor_sync(FULL_WARP_MASK, hi, offset));
  }
  const int lane = tid % WARP_SIZE;
  const int warp = tid / WARP_SIZE;
  if (lane == 0) {
    red_lo[warp] = lo;
    red_hi[warp] = hi;
  }
  __syncthreads();
  if (warp == 0) {
    const int nwarps = static_cast<int>(blockDim.x) / WARP_SIZE;
    lo = lane < nwarps ? red_lo[lane] : ~uint64_t{0};
    hi = lane < nwarps ? red_hi[lane] : 0;
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
      lo = spec_min_u64(lo, __shfl_xor_sync(FULL_WARP_MASK, lo, offset));
      hi = spec_max_u64(hi, __shfl_xor_sync(FULL_WARP_MASK, hi, offset));
    }
    if (lane == 0) {
      req_count[bid] = snap_count;
      if (snap_count > 0) {
        atomicMin(reinterpret_cast<unsigned long long*>(global_min), static_cast<unsigned long long>(lo));
        atomicMax(reinterpret_cast<unsigned long long*>(global_max), static_cast<unsigned long long>(hi));
      }
    }
  }
  (void)host_base;
  (void)host_row_bytes;
}

template <
    int NUM_TOP_K,
    int HOT_BUFFER_SIZE,
    int ITEM_SIZE_BYTES,
    int NUM_STEPS,
    bool RecordMissPlan,
    bool USE_PDL,
    bool LateBoundHostBase,
    int WORKSPACE_CAPACITY>
__global__ void load_cache_to_device_buffer_spec_commit_kernel(
    const int32_t* __restrict__ top_k_tokens,
    int32_t* __restrict__ top_k_device_locs,
    int32_t* __restrict__ device_buffer_tokens,
    int32_t* __restrict__ device_buffer_locs,
    const int64_t* __restrict__ host_cache_locs,
    const void* __restrict__ host_cache_k,
    void* __restrict__ device_buffer_k,
    const int64_t* __restrict__ req_pool_indices,
    const int32_t* __restrict__ seq_lens,
    const int64_t* __restrict__ host_binding,
    SpecCacheState cache_state,
    SpecMissWorkspace miss_workspace,
    const int32_t* __restrict__ num_real_reqs,
    int64_t* __restrict__ miss_src_out,
    int32_t* __restrict__ miss_dst_out,
    int32_t* __restrict__ miss_count_out,
    int64_t top_k_tokens_stride,
    int64_t top_k_device_locs_stride,
    int64_t buffer_stride_0,
    int64_t host_stride,
    int64_t plan_stride) {
  const int bid = blockIdx.x;
  if (bid >= num_real_reqs[0]) return;

  const int lane_id = threadIdx.x % WARP_SIZE;
  const int64_t rid = req_pool_indices[bid];
  constexpr int64_t total_occurrences = NUM_STEPS * NUM_TOP_K;
  using RingState = PackedRingState<HOT_BUFFER_SIZE>;
  const int32_t packed_ring_state = cache_state.ring_state[rid];
  const int32_t cache_epoch = RingState::next_epoch(packed_ring_state);
  const int32_t clock_cursor = RingState::cursor(packed_ring_state);
  const int64_t buffer_offset = rid * buffer_stride_0;
  int32_t* req_device_buffer_tokens = device_buffer_tokens + buffer_offset;
  int32_t* req_device_buffer_locs = device_buffer_locs + buffer_offset;
  int64_t* req_ring_hash_keys = cache_state.hash_primary + rid * cache_state.hash_stride;
  int64_t* req_ring_hash_vals = cache_state.hash_secondary + rid * cache_state.hash_stride;
  int32_t* req_cache_ref_bits = cache_state.ref_epochs + rid * cache_state.ref_epoch_stride;
  int32_t* req_scratch_locs = miss_workspace.locs + rid * miss_workspace.loc_stride;
  int32_t* req_scratch_tokens = miss_workspace.metadata + rid * miss_workspace.metadata_stride;
  const auto* req_scratch_table = reinterpret_cast<const unsigned long long*>(req_scratch_tokens);
  auto* req_scratch_indices = reinterpret_cast<unsigned long long*>(req_scratch_tokens) + WORKSPACE_CAPACITY;
  int32_t* req_compact_hash_positions = req_scratch_tokens + 4 * WORKSPACE_CAPACITY;
  const int64_t* req_host_cache_locs = host_cache_locs + rid * host_stride;
  const char* host_base = static_cast<const char*>(host_cache_k);
  int64_t host_row_bytes = ITEM_SIZE_BYTES;
  if constexpr (LateBoundHostBase) {
    host_base = reinterpret_cast<const char*>(host_binding[0]);
    host_row_bytes = host_binding[1];
  }
  const int32_t* req_top_k_tokens = top_k_tokens + bid * top_k_tokens_stride;
  int32_t* req_top_k_device_locs = top_k_device_locs + bid * top_k_device_locs_stride;
  int32_t* req_work_count = miss_workspace.counters + miss_workspace.counter_capacity + rid;
  int32_t* req_union_hit_count = miss_workspace.counters + 2 * miss_workspace.counter_capacity + rid;
  int32_t* req_scratch_generation = miss_workspace.counters + 3 * miss_workspace.counter_capacity + rid;
  const uint32_t packed_scratch_generation = static_cast<uint32_t>(*req_scratch_generation);
  const bool hash_degraded = (packed_scratch_generation & HASH_DEGRADED_FLAG) != 0;
  uint32_t next_scratch_epoch = (packed_scratch_generation & SCRATCH_EPOCH_MASK) + 1;
  next_scratch_epoch = next_scratch_epoch > SCRATCH_EPOCH_MASK ? 1 : next_scratch_epoch;
  const int32_t scratch_epoch = static_cast<int32_t>(next_scratch_epoch);
  const int32_t miss_count = *req_work_count;
  const int32_t union_hit_count = *req_union_hit_count;
  const bool scratch_overflow = miss_count > miss_workspace.loc_stride;
  const int64_t compact_iterations = (miss_count + blockDim.x - 1) / blockDim.x;
  const bool lock_free_single_pass = compact_iterations == 1;

  // The union fast path can preserve every token needed by this speculative group.
  // Its victim selection below partitions the ring by miss ordinal, avoiding
  // a full hot-cache scan while keeping all current union hits protected.
  __shared__ int32_t s_use_union_clock;
  __shared__ int32_t s_approx_admission_budget;
  __shared__ int32_t s_hash_degraded;
  // Threads whose CLOCK sample missed share one pass over the hot buffer instead of
  // each scanning all HOT_BUFFER_SIZE slots. The commit launch uses 512 threads.
  constexpr int kCommitThreads = 512;
  __shared__ int coop_victims[kCommitThreads];
  __shared__ int coop_count;
  __shared__ int coop_grab;
  if (threadIdx.x == 0) {
    s_use_union_clock = miss_count + union_hit_count <= HOT_BUFFER_SIZE;
    const int32_t mandatory_direct_misses =
        scratch_overflow ? miss_count - static_cast<int32_t>(miss_workspace.loc_stride) : 0;
    s_approx_admission_budget =
        s_use_union_clock ? 0
                          : (scratch_overflow ? max(0, HOT_BUFFER_SIZE - union_hit_count - mandatory_direct_misses)
                                              : HOT_BUFFER_SIZE);
    s_hash_degraded = hash_degraded;
  }
  __syncthreads();
  if (!s_use_union_clock) {
    // The complete union is already available from hot + scratch for this
    // attention call. Only the cache update is approximate: keep the most
    // recent speculative working set and avoid replaying four LRU passes.
    if (!scratch_overflow) {
      for (int32_t slot = threadIdx.x; slot < HOT_BUFFER_SIZE; slot += blockDim.x) {
        req_cache_ref_bits[slot] = 0;
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      *req_union_hit_count = 0;
    }
    __syncthreads();
    constexpr int64_t admission_step = NUM_STEPS > APPROX_ADMISSION_STEPS ? NUM_STEPS - APPROX_ADMISSION_STEPS : 0;
    const int64_t admission_start = admission_step * NUM_TOP_K;
    for (int64_t occ = admission_start + threadIdx.x; occ < total_occurrences; occ += blockDim.x) {
      const int32_t token = req_top_k_tokens[occ];
      if (token < 0) {
        continue;
      }
      const int32_t slot = hot_cache_lookup<HOT_BUFFER_SIZE>(
          req_ring_hash_keys,
          req_ring_hash_vals,
          cache_state.hash_size,
          token,
          req_device_buffer_tokens,
          s_hash_degraded != 0);
      if (slot >= 0) {
        mark_cache_epoch(req_cache_ref_bits + slot, cache_epoch);
        continue;
      }
      const int32_t unique_idx = scratch_union_lookup(
          req_scratch_table, req_scratch_indices, WORKSPACE_CAPACITY, static_cast<uint32_t>(scratch_epoch), token);
      if (unique_idx >= 0 && unique_idx < miss_workspace.loc_stride) {
        const int32_t old_metadata = atomicOr(req_compact_hash_positions + unique_idx, COMPACT_APPROX_CLAIM_FLAG);
        if ((old_metadata & COMPACT_APPROX_CLAIM_FLAG) == 0) {
          const int32_t admission_ordinal = atomicAdd(req_union_hit_count, 1);
          if (admission_ordinal < s_approx_admission_budget) {
            atomicOr(req_compact_hash_positions + unique_idx, COMPACT_APPROX_ADMIT_FLAG);
          }
        }
      }
    }
    __syncthreads();
  }

  for (int64_t iteration = 0; iteration < compact_iterations; ++iteration) {
    const int64_t compact_idx = threadIdx.x + iteration * blockDim.x;
    bool copy_owner = false;
    int64_t copy_src_loc = -1;
    int32_t copy_dst_loc = -1;
    int64_t hash_pos = -1;
    int32_t token = -1;
    int32_t unique_idx = -1;
    int32_t victim = -1;
    bool direct_overflow = false;
    bool rotate_compact = false;

    if (compact_idx < miss_count) {
      const int32_t compact_entry = req_compact_hash_positions[compact_idx];
      hash_pos = compact_entry & CompactHashPosition<WORKSPACE_CAPACITY>::MASK;
      const auto packed = req_scratch_table[hash_pos];
      const auto index_entry = req_scratch_indices[hash_pos];
      if (static_cast<uint32_t>(packed >> 32) == static_cast<uint32_t>(scratch_epoch) &&
          static_cast<uint32_t>(index_entry >> 32) == static_cast<uint32_t>(scratch_epoch)) {
        token = static_cast<int32_t>(static_cast<uint32_t>(packed));
        unique_idx = static_cast<int32_t>(static_cast<uint32_t>(index_entry));
        direct_overflow = scratch_overflow && unique_idx >= miss_workspace.loc_stride;
        const bool approximate_admission = !s_use_union_clock && (compact_entry & COMPACT_APPROX_ADMIT_FLAG) != 0;
        rotate_compact = unique_idx < miss_workspace.loc_stride && (s_use_union_clock || approximate_admission);

        if ((direct_overflow || rotate_compact) && s_use_union_clock) {
          uint32_t oldest_age = 0;
          const int32_t partition_size = (HOT_BUFFER_SIZE - 1 - compact_idx) / miss_count + 1;
          const int32_t sample_count = min(partition_size, CLOCK_VICTIM_SAMPLES);
          for (int32_t sample = 0; sample < sample_count; ++sample) {
            const int32_t partition_offset = sample * partition_size / sample_count;
            const int32_t linear = compact_idx + partition_offset * miss_count;
            const int32_t candidate = (clock_cursor + linear) % HOT_BUFFER_SIZE;
            const int32_t ref_epoch = req_cache_ref_bits[candidate];
            if (ref_epoch == cache_epoch) {
              continue;
            }
            const uint32_t age =
                (static_cast<uint32_t>(cache_epoch) - static_cast<uint32_t>(ref_epoch)) & RingState::EPOCH_MASK;
            if (victim < 0 || age > oldest_age) {
              victim = candidate;
              oldest_age = age;
            }
          }
          if (victim >= 0) {
            req_cache_ref_bits[victim] = cache_epoch;
          }
        } else if (direct_overflow || rotate_compact) {
          const int32_t scratch_capacity = static_cast<int32_t>(miss_workspace.loc_stride);
          const int32_t victim_count = direct_overflow ? miss_count - scratch_capacity : miss_count;
          const int32_t victim_ordinal = direct_overflow ? unique_idx - scratch_capacity : unique_idx;
          for (int32_t linear = victim_ordinal; linear < HOT_BUFFER_SIZE; linear += victim_count) {
            const int32_t candidate = static_cast<int32_t>(
                (static_cast<uint32_t>(linear) * 2654435761u + static_cast<uint32_t>(cache_epoch)) % HOT_BUFFER_SIZE);
            const int32_t observed = req_cache_ref_bits[candidate];
            if (observed == cache_epoch) {
              continue;
            }
            if (lock_free_single_pass) {
              req_cache_ref_bits[candidate] = cache_epoch;
              victim = candidate;
              break;
            }
            if (atomicCAS(req_cache_ref_bits + candidate, observed, cache_epoch) == observed) {
              victim = candidate;
              break;
            }
          }
        }
      }
    }

    // Ring partitions are disjoint. Mark their direct choices before the threads that
    // still need a slot take one from a single cooperative pass over the hot buffer.
    __syncthreads();

    const bool need_victim = (direct_overflow || rotate_compact) && victim < 0;
    if (threadIdx.x == 0) {
      coop_count = 0;
    }
    __syncthreads();
    if (__syncthreads_or(need_victim)) {
      for (int slot = static_cast<int>(threadIdx.x); slot < HOT_BUFFER_SIZE; slot += static_cast<int>(blockDim.x)) {
        if (req_cache_ref_bits[slot] != cache_epoch) {
          const int pos = atomicAdd(&coop_count, 1);
          if (pos < kCommitThreads) {
            coop_victims[pos] = slot;
          }
        }
      }
      __syncthreads();
      if (threadIdx.x == 0) {
        coop_grab = 0;
      }
      __syncthreads();
      if (need_victim) {
        const int pos = atomicAdd(&coop_grab, 1);
        if (pos < coop_count && pos < kCommitThreads) {
          victim = coop_victims[pos];
          req_cache_ref_bits[victim] = cache_epoch;
        }
      }
      __syncthreads();
    }

    if (direct_overflow || rotate_compact) {
      if (victim >= 0) {
        const int32_t old_loc = req_device_buffer_locs[victim];
        const int32_t new_loc = direct_overflow ? old_loc : req_scratch_locs[unique_idx];
        if (new_loc >= 0 && old_loc >= 0) {
          const int32_t old_token = req_device_buffer_tokens[victim];
          req_device_buffer_tokens[victim] = token;
          req_cache_ref_bits[victim] = cache_epoch;
          if (rotate_compact) {
            req_device_buffer_locs[victim] = new_loc;
            req_scratch_locs[unique_idx] = old_loc;
          } else {
            const auto epoch_bits = static_cast<unsigned long long>(static_cast<uint32_t>(scratch_epoch)) << 32;
            atomicExch(req_scratch_indices + hash_pos, epoch_bits | static_cast<uint32_t>(old_loc));
            copy_src_loc = req_host_cache_locs[token];
            copy_dst_loc = old_loc;
            copy_owner = copy_src_loc >= 0;
          }
          ring_hash_erase_atomic<HOT_BUFFER_SIZE>(
              req_ring_hash_keys, req_ring_hash_vals, cache_state.hash_size, old_token, victim);
          const int32_t inserted_slot = ring_hash_insert_atomic<HOT_BUFFER_SIZE>(
              req_ring_hash_keys, req_ring_hash_vals, cache_state.hash_size, token, victim);
          if (inserted_slot < 0) {
            atomicExch(&s_hash_degraded, 1);
          }
        }
      } else if (direct_overflow) {
        const auto epoch_bits = static_cast<unsigned long long>(static_cast<uint32_t>(scratch_epoch)) << 32;
        atomicExch(req_scratch_indices + hash_pos, epoch_bits | UINT32_MAX);
      }
    }

    BallotMask copy_mask = __ballot_sync(FULL_WARP_MASK, copy_owner);
    while (copy_mask != 0) {
      const int owner_lane = first_set_lane(copy_mask);
      const int64_t src_loc = __shfl_sync(FULL_WARP_MASK, copy_src_loc, owner_lane);
      const int32_t dst_loc = __shfl_sync(FULL_WARP_MASK, copy_dst_loc, owner_lane);
      if (src_loc >= 0 && dst_loc >= 0) {
        if constexpr (RecordMissPlan) {
          const int32_t miss_idx = __shfl_sync(FULL_WARP_MASK, unique_idx, owner_lane);
          if (lane_id == owner_lane) {
            miss_src_out[bid * plan_stride + miss_idx] = src_loc;
            miss_dst_out[bid * plan_stride + miss_idx] = dst_loc;
          }
        }
        const auto src_k = host_base + src_loc * host_row_bytes;
        auto dst_k = static_cast<char*>(device_buffer_k) + static_cast<int64_t>(dst_loc) * ITEM_SIZE_BYTES;
        transfer_item_warp<ITEM_SIZE_BYTES>(lane_id, src_k, dst_k);
      }
      copy_mask &= ~(static_cast<BallotMask>(1) << owner_lane);
    }
  }

  __syncthreads();
  if (scratch_overflow) {
    for (int64_t occ = threadIdx.x; occ < total_occurrences; occ += blockDim.x) {
      if (req_top_k_device_locs[occ] >= 0) {
        continue;
      }
      const int32_t token = req_top_k_tokens[occ];
      if (token < 0 || token >= seq_lens[bid * NUM_STEPS + occ / NUM_TOP_K]) {
        continue;
      }

      int32_t hash_pos = hash_slot(token, WORKSPACE_CAPACITY);
      for (int64_t attempt = 0; attempt < WORKSPACE_CAPACITY; ++attempt) {
        const auto packed = req_scratch_table[hash_pos];
        if (static_cast<uint32_t>(packed >> 32) != static_cast<uint32_t>(scratch_epoch)) {
          break;
        }
        if (static_cast<uint32_t>(packed) == static_cast<uint32_t>(token)) {
          const auto index_entry = req_scratch_indices[hash_pos];
          if (static_cast<uint32_t>(index_entry >> 32) == static_cast<uint32_t>(scratch_epoch)) {
            const uint32_t resolved_loc = static_cast<uint32_t>(index_entry);
            if (resolved_loc != UINT32_MAX) {
              req_top_k_device_locs[occ] = static_cast<int32_t>(resolved_loc);
            }
          }
          break;
        }
        hash_pos = next_hash_slot(hash_pos, WORKSPACE_CAPACITY);
      }
    }
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    miss_workspace.counters[rid] = miss_count;
    if constexpr (RecordMissPlan) {
      miss_count_out[bid] = miss_count;
    }
    *req_work_count = 0;
    *req_union_hit_count = 0;
    *req_scratch_generation =
        static_cast<int32_t>(static_cast<uint32_t>(scratch_epoch) | (s_hash_degraded != 0 ? HASH_DEGRADED_FLAG : 0));
    const int32_t next_cursor =
        miss_count > 0 ? (clock_cursor + min(miss_count, HOT_BUFFER_SIZE)) % HOT_BUFFER_SIZE : clock_cursor;
    cache_state.ring_state[rid] = RingState::pack(cache_epoch, next_cursor);
  }
}

// Host-address-ordered copy of the unique misses gather just claimed.
// A handful of CTAs walk every request's rows bucket by bucket, and each warp keeps
// the current host line in flight before it stores. Overflow rows that did not fit
// in the scratch buffer stay on the commit kernel's copy path.
constexpr int kSpecCopyMaxBuckets = 256;
constexpr int kSpecCopyCtas = 6;
constexpr int kSpecCopyThreads = 1024;
constexpr int kSpecPlanThreads = 256;

inline size_t spec_align16(size_t n) {
  return (n + 15u) & ~size_t{15};
}

struct SpecCopyLayout {
  size_t raw_src;
  size_t raw_dst;
  size_t sorted_src;
  size_t sorted_dst;
  size_t offsets;
  size_t req_count;
  size_t global_min;
  size_t bytes;
};

inline SpecCopyLayout spec_copy_layout(int64_t batch, int64_t capacity) {
  SpecCopyLayout layout{};
  size_t cursor = 0;
  auto place = [&](size_t nbytes) {
    const size_t at = cursor;
    cursor = spec_align16(cursor + nbytes);
    return at;
  };
  const size_t rows = static_cast<size_t>(batch) * static_cast<size_t>(capacity);
  layout.raw_src = place(rows * sizeof(int64_t));
  layout.raw_dst = place(rows * sizeof(int32_t));
  layout.sorted_src = place(rows * sizeof(int64_t));
  layout.sorted_dst = place(rows * sizeof(int32_t));
  layout.offsets = place(static_cast<size_t>(batch) * static_cast<size_t>(kSpecCopyMaxBuckets + 1) * sizeof(int32_t));
  layout.req_count = place(static_cast<size_t>(batch) * sizeof(int32_t));
  layout.global_min = place(2 * sizeof(uint64_t));
  layout.bytes = cursor;
  return layout;
}

inline int spec_copy_smem_bytes(int buckets, int groups) {
  const int width = buckets + 1;
  const int entries = groups * width;
  const int table = (entries + 3) / 4 * 4;
  const int stride = groups | 1;
  return (table + width + buckets * stride) * static_cast<int>(sizeof(int));
}

inline int spec_copy_buckets(int groups) {
  int buckets = kSpecCopyMaxBuckets;
  while (buckets > 1 && spec_copy_smem_bytes(buckets, groups) > 48 * 1024) {
    buckets >>= 1;
  }
  return buckets;
}

// Counting-sort one request's misses into host-index buckets. Empty requests write a zero row
// so the copy kernel can treat every batch slot uniformly.
__global__ void spec_bucket_copy_plan(
    const int32_t* __restrict__ req_count,
    const uint64_t* __restrict__ global_min,
    const uint64_t* __restrict__ global_max,
    const int64_t* __restrict__ raw_src,
    const int32_t* __restrict__ raw_dst,
    int64_t* __restrict__ sorted_src,
    int32_t* __restrict__ sorted_dst,
    int32_t* __restrict__ offsets,
    int capacity,
    int buckets) {
  __shared__ int hist[kSpecCopyMaxBuckets + 1];
  __shared__ int cursor[kSpecCopyMaxBuckets];
  const int bid = static_cast<int>(blockIdx.x);
  const int width = buckets + 1;
  const int count = req_count[bid];
  if (count <= 0) {
    for (int bucket = static_cast<int>(threadIdx.x); bucket < width; bucket += kSpecPlanThreads) {
      offsets[static_cast<int64_t>(bid) * width + bucket] = 0;
    }
    return;
  }

  const uint64_t lo = *global_min;
  const uint64_t hi = *global_max;
  int shift = 0;
  const uint64_t span = hi >= lo ? (hi - lo + 1) : 1;
  while (shift < 62 && (span >> shift) > static_cast<uint64_t>(buckets)) {
    ++shift;
  }

  for (int bucket = static_cast<int>(threadIdx.x); bucket < buckets; bucket += kSpecPlanThreads) {
    hist[bucket] = 0;
  }
  __syncthreads();

  const int64_t base = static_cast<int64_t>(bid) * capacity;
  for (int i = static_cast<int>(threadIdx.x); i < count; i += kSpecPlanThreads) {
    const uint64_t src = static_cast<uint64_t>(raw_src[base + i]);
    uint64_t key = (src - lo) >> shift;
    if (key >= static_cast<uint64_t>(buckets)) {
      key = static_cast<uint64_t>(buckets - 1);
    }
    atomicAdd(hist + static_cast<int>(key), 1);
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    int sum = 0;
    for (int bucket = 0; bucket < buckets; ++bucket) {
      const int n = hist[bucket];
      hist[bucket] = sum;
      cursor[bucket] = sum;
      sum += n;
    }
    hist[buckets] = sum;
  }
  __syncthreads();

  for (int bucket = static_cast<int>(threadIdx.x); bucket < width; bucket += kSpecPlanThreads) {
    offsets[static_cast<int64_t>(bid) * width + bucket] = hist[bucket];
  }
  for (int i = static_cast<int>(threadIdx.x); i < count; i += kSpecPlanThreads) {
    const int64_t src = raw_src[base + i];
    const int32_t dst = raw_dst[base + i];
    uint64_t key = (static_cast<uint64_t>(src) - lo) >> shift;
    if (key >= static_cast<uint64_t>(buckets)) {
      key = static_cast<uint64_t>(buckets - 1);
    }
    const int slot = atomicAdd(cursor + static_cast<int>(key), 1);
    sorted_src[base + slot] = src;
    sorted_dst[base + slot] = dst;
  }
}

template <bool Vectorized>
__device__ __forceinline__ void spec_copy_row(int lane, const char* src, char* dst, int nbytes) {
  if constexpr (Vectorized) {
    const int vectors = nbytes / 16;
    const auto* src4 = reinterpret_cast<const uint4*>(src);
    auto* dst4 = reinterpret_cast<uint4*>(dst);
    int done = 0;
    while (done < vectors) {
      const int remain = vectors - done;
      const int n = remain < 2 * WARP_SIZE ? remain : 2 * WARP_SIZE;
      uint4 head, tail;
      if (lane < n) {
        head = __ldg(src4 + done + lane);
      }
      if (lane + WARP_SIZE < n) {
        tail = __ldg(src4 + done + lane + WARP_SIZE);
      }
      if (lane < n) {
        dst4[done + lane] = head;
      }
      if (lane + WARP_SIZE < n) {
        dst4[done + lane + WARP_SIZE] = tail;
      }
      done += n;
    }
  } else {
    const int words = nbytes / 8;
    const auto* src8 = reinterpret_cast<const uint64_t*>(src);
    auto* dst8 = reinterpret_cast<uint64_t*>(dst);
    for (int i = lane; i < words; i += WARP_SIZE) {
      dst8[i] = __ldg(src8 + i);
    }
    for (int i = words * 8 + lane; i < nbytes; i += WARP_SIZE) {
      dst[i] = src[i];
    }
  }
}

// grid is kSpecCopyCtas. Dynamic smem holds the bucket offsets of the whole batch.
template <bool Vectorized>
__global__ void spec_bucketed_copy(
    const void* __restrict__ host_cache,
    const int64_t* __restrict__ host_binding,
    void* __restrict__ device_buffer,
    const int64_t* __restrict__ sorted_src,
    const int32_t* __restrict__ sorted_dst,
    const int32_t* __restrict__ offsets,
    int groups,
    int capacity,
    int buckets,
    int64_t item_size_bytes) {
  extern __shared__ __align__(16) int spec_copy_storage[];
  const int width = buckets + 1;
  const int entries = groups * width;
  const int within_stride = groups | 1;
  int* table = spec_copy_storage;
  int* base = table + (entries + 3) / 4 * 4;
  int* within = base + width;
  const int lane = threadIdx.x % WARP_SIZE;

  {
    const int vectors = entries / 4;
    const auto* source = reinterpret_cast<const int4*>(offsets);
    auto* target = reinterpret_cast<int4*>(table);
    for (int index = static_cast<int>(threadIdx.x); index < vectors; index += kSpecCopyThreads) {
      target[index] = source[index];
    }
    for (int index = vectors * 4 + static_cast<int>(threadIdx.x); index < entries; index += kSpecCopyThreads) {
      table[index] = offsets[index];
    }
  }
  __syncthreads();

  for (int bucket = static_cast<int>(threadIdx.x); bucket < width; bucket += kSpecCopyThreads) {
    int before = 0;
    int inside = 0;
    for (int group = 0; group < groups; ++group) {
      const int lower = table[group * width + bucket];
      before += lower;
      if (bucket < buckets) {
        within[bucket * within_stride + group] = inside;
        inside += table[group * width + bucket + 1] - lower;
      }
    }
    base[bucket] = before;
  }
  __syncthreads();

  const int count = base[buckets];
  int bucket_step = 1;
  int group_step = 1;
  while (bucket_step * 2 <= buckets) {
    bucket_step *= 2;
  }
  while (group_step * 2 <= groups) {
    group_step *= 2;
  }
  auto lookup = [&](int index) {
    int bucket = 0;
    for (int step = bucket_step; step > 0; step >>= 1) {
      if (bucket + step < buckets && base[bucket + step] <= index) {
        bucket += step;
      }
    }
    const int rest = index - base[bucket];
    const int* prefix = within + bucket * within_stride;
    int group = 0;
    for (int step = group_step; step > 0; step >>= 1) {
      if (group + step < groups && prefix[group + step] <= rest) {
        group += step;
      }
    }
    const int local = table[group * width + bucket] + rest - prefix[group];
    return static_cast<int64_t>(group) * capacity + local;
  };

  const char* host_base = static_cast<const char*>(host_cache);
  int64_t host_row_bytes = item_size_bytes;
  if (host_binding != nullptr) {
    host_base = reinterpret_cast<const char*>(host_binding[0]);
    host_row_bytes = host_binding[1];
  }
  auto* device_base = static_cast<char*>(device_buffer);
  const int warps = kSpecCopyThreads / WARP_SIZE;
  const int64_t step = static_cast<int64_t>(gridDim.x) * warps;
  int64_t index = static_cast<int64_t>(blockIdx.x) * warps + threadIdx.x / WARP_SIZE;

  int64_t src_loc = 0;
  int32_t dst_loc = 0;
  auto resolve = [&](int64_t row) {
    const int64_t pos = lookup(static_cast<int>(row));
    src_loc = sorted_src[pos];
    dst_loc = sorted_dst[pos];
  };
  if (index < count) {
    resolve(index);
  }
  for (; index < count; index += step) {
    const char* src_ptr = host_base + src_loc * host_row_bytes;
    char* dst_ptr = device_base + static_cast<int64_t>(dst_loc) * item_size_bytes;
    const bool vector_row =
        Vectorized && ((reinterpret_cast<uintptr_t>(src_ptr) | reinterpret_cast<uintptr_t>(dst_ptr)) % 16u) == 0;
    if (vector_row && item_size_bytes <= 2 * WARP_SIZE * 16) {
      const int vectors = static_cast<int>(item_size_bytes / 16);
      const auto* src4 = reinterpret_cast<const uint4*>(src_ptr);
      auto* dst4 = reinterpret_cast<uint4*>(dst_ptr);
      uint4 head, tail;
      if (lane < vectors) {
        head = __ldg(src4 + lane);
      }
      if (lane + WARP_SIZE < vectors) {
        tail = __ldg(src4 + lane + WARP_SIZE);
      }
      if (index + step < count) {
        resolve(index + step);
      }
      if (lane < vectors) {
        dst4[lane] = head;
      }
      if (lane + WARP_SIZE < vectors) {
        dst4[lane + WARP_SIZE] = tail;
      }
    } else {
      if (index + step < count) {
        resolve(index + step);
      }
      if (vector_row) {
        spec_copy_row<true>(lane, src_ptr, dst_ptr, static_cast<int>(item_size_bytes));
      } else {
        spec_copy_row<false>(lane, src_ptr, dst_ptr, static_cast<int>(item_size_bytes));
      }
    }
  }
}

// Commit only swaps directory metadata. The copy reads a snapshot, so the two
// kernels can run together. A side stream is created on the first eager call.
// CUDA-graph capture keeps both kernels on the capturing stream. The stream and
// event APIs below are not aliased for USE_ROCM, so that build stays on one stream.
#ifndef USE_ROCM
struct SpecCommitOverlap {
  cudaStream_t stream = nullptr;
  cudaEvent_t ready = nullptr;
  cudaEvent_t done = nullptr;
};

inline SpecCommitOverlap* spec_commit_overlap(int device) {
  return &host::init_once(device, [] {
    SpecCommitOverlap slot{};
    auto cleanup = [&]() {
      if (slot.done != nullptr) cudaEventDestroy(slot.done);
      if (slot.ready != nullptr) cudaEventDestroy(slot.ready);
      if (slot.stream != nullptr) cudaStreamDestroy(slot.stream);
    };
    auto create_checked = [&](cudaError_t err) {
      if (err != cudaSuccess) {
        cleanup();
        CHECK_CUDA(err);
      }
    };
    // Supported runtimes bind the execution thread to the tensor's GPU.
    create_checked(cudaStreamCreateWithFlags(&slot.stream, cudaStreamNonBlocking));
    create_checked(cudaEventCreateWithFlags(&slot.ready, cudaEventDisableTiming));
    create_checked(cudaEventCreateWithFlags(&slot.done, cudaEventDisableTiming));
    return slot;
  });
}
#endif

__global__ void spec_init_copy_span(unsigned long long* span) {
  span[0] = ~0ull;
  span[1] = 0;
}

template <
    int BLOCK_SIZE,
    int NUM_TOP_K,
    int HOT_BUFFER_SIZE,
    int ITEM_SIZE_BYTES,
    int NUM_STEPS,
    bool RecordMissPlan,
    bool USE_PDL,
    bool PassThroughDeviceLocs = false,
    bool LateBoundHostBase = false,
    int WORKSPACE_CAPACITY = NUM_STEPS * NUM_TOP_K>
void load_cache_to_device_buffer_spec(
    tvm::ffi::TensorView top_k_tokens,
    tvm::ffi::TensorView device_buffer_tokens,
    tvm::ffi::TensorView host_cache_locs,
    tvm::ffi::TensorView device_buffer_locs,
    tvm::ffi::Optional<tvm::ffi::TensorView> host_cache_k,
    tvm::ffi::TensorView device_buffer_k,
    tvm::ffi::TensorView top_k_device_locs,
    tvm::ffi::TensorView req_pool_indices,
    tvm::ffi::TensorView seq_lens,
    tvm::ffi::TensorView cache_index,
    tvm::ffi::TensorView cache_policy,
    tvm::ffi::TensorView scratch_locs,
    tvm::ffi::TensorView scratch_state,
    tvm::ffi::TensorView num_real_reqs,
    int64_t page_size,
    tvm::ffi::Optional<tvm::ffi::TensorView> miss_src_out,
    tvm::ffi::Optional<tvm::ffi::TensorView> miss_dst_out,
    tvm::ffi::Optional<tvm::ffi::TensorView> miss_count_out,
    tvm::ffi::Optional<tvm::ffi::TensorView> device_locs,
    tvm::ffi::Optional<tvm::ffi::TensorView> host_binding,
    tvm::ffi::TensorView copy_workspace) {
  using namespace host;

  static_assert(
      (NUM_STEPS >= 2 && NUM_STEPS <= 8) || (NUM_STEPS == 1 && PassThroughDeviceLocs),
      "HiSparse speculative swap requires 2-8 steps, or 1 step with PassThroughDeviceLocs.");
  static_assert(NUM_TOP_K >= 1024, "HiSparse speculative swap requires top_k >= 1024.");
  static_assert(NUM_STEPS * NUM_TOP_K <= 16384, "HiSparse speculative swap supports at most 16384 occurrences.");
  static_assert(
      WORKSPACE_CAPACITY >= NUM_STEPS * NUM_TOP_K && WORKSPACE_CAPACITY <= 16384,
      "HiSparse speculative metadata must cover every occurrence and fit the compact hash index.");
  static_assert(
      ITEM_SIZE_BYTES > 0 && ITEM_SIZE_BYTES % 8 == 0,
      "HiSparse speculative swap requires positive 8-byte-aligned item_size_bytes.");
#ifndef USE_ROCM
  static_assert(
      ITEM_SIZE_BYTES == 8 || ITEM_SIZE_BYTES % 16 == 0,
      "CUDA HiSparse speculative swap requires 8-byte or 16-byte-multiple item_size_bytes.");
#endif

  constexpr int64_t total_occurrences = NUM_STEPS * NUM_TOP_K;
  constexpr uintptr_t kItemAlign = (ITEM_SIZE_BYTES % 16 == 0) ? 16u : 8u;

  auto cuda_device = SymbolicDevice{};
  cuda_device.set_options<kDLGPU>();

  auto bs_sym = SymbolicSize{"batch_size"};
  TensorMatcher({bs_sym, NUM_STEPS, NUM_TOP_K})  //
      .with_strides({-1, NUM_TOP_K, 1})
      .with_dtype<int32_t>()
      .with_device(cuda_device)
      .verify(top_k_tokens);
  TensorMatcher({bs_sym, NUM_STEPS, NUM_TOP_K})  //
      .with_strides({-1, NUM_TOP_K, 1})
      .with_dtype<int32_t>()
      .with_device(cuda_device)
      .verify(top_k_device_locs);
  const auto bs = bs_sym.unwrap();
  const auto top_k_tokens_stride = top_k_tokens.stride(0);
  const auto top_k_device_locs_stride = top_k_device_locs.stride(0);

  TensorMatcher({bs_sym})  //
      .with_dtype<int64_t>()
      .with_device(cuda_device)
      .verify(req_pool_indices);
  TensorMatcher({bs * NUM_STEPS})  //
      .with_dtype<int32_t>()
      .with_device(cuda_device)
      .verify(seq_lens);
  TensorMatcher({1})  //
      .with_dtype<int32_t>()
      .with_device(cuda_device)
      .verify(num_real_reqs);

  TensorMatcher({-1, -1})  //
      .with_dtype<int32_t>()
      .with_device(cuda_device)
      .verify(scratch_locs);
  const auto num_request_slots = scratch_locs.size(0);
  const auto scratch_capacity = scratch_locs.size(1);
  CHECK_HOST(num_request_slots > 0 && scratch_capacity > 0) << num_request_slots << ' ' << scratch_capacity;

  auto buf_reqs = SymbolicSize{"device_buffer_reqs"};
  auto buf_cols = SymbolicSize{"device_buffer_cols"};
  auto buffer_stride_0_sym = SymbolicSize{"buffer_stride_0"};
  TensorMatcher({buf_reqs, buf_cols})  //
      .with_strides({buffer_stride_0_sym, 1})
      .with_dtype<int32_t>()
      .with_device(cuda_device)
      .verify(device_buffer_tokens)
      .verify(device_buffer_locs);
  const auto buffer_stride_0 = buffer_stride_0_sym.unwrap();
  CHECK_HOST(page_size >= 0) << page_size;
  CHECK_HOST(buf_reqs.unwrap() >= num_request_slots) << buf_reqs.unwrap() << ' ' << num_request_slots;
  CHECK_HOST(buf_cols.unwrap() >= HOT_BUFFER_SIZE + page_size) << buf_cols.unwrap() << ' ' << page_size;
  if constexpr (!PassThroughDeviceLocs) {
    if (page_size == 4) {
      CHECK_HOST(HOT_BUFFER_SIZE % 4 == 0) << HOT_BUFFER_SIZE;
      TensorMatcher({-1, -1})  //
          .with_strides({-1, 1})
          .ensure_alignment(16)
          .verify(device_buffer_tokens);
    }
  }

  auto host_reqs = SymbolicSize{"host_cache_locs_reqs"};
  auto host_stride_sym = SymbolicSize{"host_stride"};
  TensorMatcher({host_reqs, host_stride_sym})  //
      .with_dtype<int64_t>()
      .with_device(cuda_device)
      .verify(host_cache_locs);
  const auto host_stride = host_stride_sym.unwrap();
  CHECK_HOST(host_reqs.unwrap() >= num_request_slots) << host_reqs.unwrap() << ' ' << num_request_slots;
  CHECK_HOST(host_stride <= PackedRingEntry<HOT_BUFFER_SIZE>::TOKEN_CAPACITY) << host_stride;

  TensorMatcher({-1, 2, -1})  //
      .with_strides({-1, -1, 1})
      .with_dtype<int64_t>()
      .with_device(cuda_device)
      .verify(cache_index);
  const auto ring_hash_size = cache_index.size(2);
  const auto cache_index_stride_0 = cache_index.stride(0);
  const auto cache_index_stride_1 = cache_index.stride(1);
  CHECK_HOST(cache_index.size(0) >= num_request_slots) << cache_index.size(0) << ' ' << num_request_slots;
  CHECK_HOST(ring_hash_size > 0 && is_pow2<uint64_t>(ring_hash_size)) << ring_hash_size;

  TensorMatcher({-1, -1})  //
      .with_strides({-1, 1})
      .with_dtype<int32_t>()
      .with_device(cuda_device)
      .verify(cache_policy);
  const auto cache_policy_stride_0 = cache_policy.stride(0);
  CHECK_HOST(cache_policy.size(0) >= num_request_slots + 1) << cache_policy.size(0) << ' ' << num_request_slots;
  CHECK_HOST(cache_policy.size(1) >= std::max<int64_t>(HOT_BUFFER_SIZE, num_request_slots)) << cache_policy.size(1);

  TensorMatcher({-1, -1})  //
      .with_strides({-1, 1})
      .with_dtype<int32_t>()
      .with_device(cuda_device)
      .ensure_alignment(8)
      .verify(scratch_state);
  const auto scratch_state_stride_0 = scratch_state.stride(0);
  const auto min_scratch_cols = std::max<int64_t>(4 * num_request_slots, 5 * WORKSPACE_CAPACITY);
  CHECK_HOST(scratch_state.size(0) >= num_request_slots + 1) << scratch_state.size(0) << ' ' << num_request_slots;
  CHECK_HOST(scratch_state.size(1) >= min_scratch_cols) << scratch_state.size(1) << ' ' << min_scratch_cols;

  const auto device = cuda_device.unwrap();

  auto validate_kv_rows = [](const tvm::ffi::TensorView& kv, const char* name) {
    CHECK_HOST(kv.ndim() >= 1 && kv.is_contiguous()) << name;
    auto row_bytes = static_cast<int64_t>(dtype_bytes(kv.dtype()));
    for (int i = 1; i < kv.ndim(); ++i)
      row_bytes *= kv.size(i);
    CHECK_HOST(row_bytes == ITEM_SIZE_BYTES) << name << ' ' << row_bytes;
    CHECK_HOST(reinterpret_cast<uintptr_t>(kv.data_ptr()) % kItemAlign == 0) << name;
  };

  CHECK_HOST(device_buffer_k.device() == device);
  validate_kv_rows(device_buffer_k, "device_buffer");

  const void* host_cache_k_ptr = nullptr;
  const int64_t* host_binding_ptr = nullptr;
  if constexpr (LateBoundHostBase) {
    CHECK_HOST(host_binding.has_value());
    const auto view = host_binding.value();
    TensorMatcher({2})  //
        .with_dtype<int64_t>()
        .with_device(cuda_device)
        .verify(view);
    host_binding_ptr = static_cast<const int64_t*>(view.data_ptr());
  } else {
    CHECK_HOST(host_cache_k.has_value());
    const auto view = host_cache_k.value();
    const auto host_dev = view.device().device_type;
    CHECK_HOST(host_dev == kDLCPU || host_dev == kDLGPUHost) << host_dev;
    validate_kv_rows(view, "host_cache");
    host_cache_k_ptr = runtime::get_device_accessible_ptr(view);
  }

  const int32_t* device_locs_ptr = nullptr;
  int64_t device_locs_stride = 0;
  if constexpr (PassThroughDeviceLocs) {
    CHECK_HOST(device_locs.has_value());
    const auto view = device_locs.value();
    TensorMatcher({host_reqs, host_stride_sym})  //
        .with_strides({-1, 1})
        .with_dtype<int32_t>()
        .with_device(cuda_device)
        .verify(view);
    device_locs_ptr = static_cast<const int32_t*>(view.data_ptr());
    device_locs_stride = view.stride(0);
  }

  int64_t* miss_src_ptr = nullptr;
  int32_t* miss_dst_ptr = nullptr;
  int32_t* miss_count_ptr = nullptr;
  int64_t plan_stride = 0;
  if constexpr (RecordMissPlan) {
    CHECK_HOST(miss_src_out.has_value() && miss_dst_out.has_value() && miss_count_out.has_value());
    const auto src = miss_src_out.value();
    const auto dst = miss_dst_out.value();
    const auto cnt = miss_count_out.value();
    auto plan_stride_sym = SymbolicSize{"plan_stride"};
    TensorMatcher({-1, -1})  //
        .with_strides({plan_stride_sym, 1})
        .with_dtype<int64_t>()
        .with_device(cuda_device)
        .verify(src);
    TensorMatcher({-1, -1})  //
        .with_strides({plan_stride_sym, 1})
        .with_dtype<int32_t>()
        .with_device(cuda_device)
        .verify(dst);
    TensorMatcher({-1})  //
        .with_dtype<int32_t>()
        .with_device(cuda_device)
        .verify(cnt);
    plan_stride = plan_stride_sym.unwrap();
    CHECK_HOST(src.size(0) >= bs && src.size(1) >= total_occurrences) << src.size(0) << ' ' << src.size(1);
    CHECK_HOST(dst.size(0) >= bs && dst.size(1) >= total_occurrences) << dst.size(0) << ' ' << dst.size(1);
    CHECK_HOST(cnt.size(0) >= bs) << cnt.size(0) << ' ' << bs;
    miss_src_ptr = static_cast<int64_t*>(src.data_ptr());
    miss_dst_ptr = static_cast<int32_t*>(dst.data_ptr());
    miss_count_ptr = static_cast<int32_t*>(cnt.data_ptr());
  } else {
    CHECK_HOST(!miss_src_out.has_value() && !miss_dst_out.has_value() && !miss_count_out.has_value());
  }

  const auto copy_layout = spec_copy_layout(bs, WORKSPACE_CAPACITY);
  const auto copy_bytes_need = static_cast<int64_t>(copy_layout.bytes);
  TensorMatcher({-1})  //
      .with_dtype<uint8_t>()
      .with_device(cuda_device)
      .ensure_alignment(16)
      .verify(copy_workspace);
  CHECK_HOST(copy_workspace.size(0) >= copy_bytes_need) << copy_workspace.size(0) << ' ' << copy_bytes_need;

  if (bs == 0) return;

  // Preserve the device kernels' independent restrict-qualified views while
  // exposing only four packed tensors through FFI. Row 0 is the control
  // plane; request-owned rows begin at row 1.
  auto* cache_index_ptr = static_cast<int64_t*>(cache_index.data_ptr());
  auto* cache_policy_ptr = static_cast<int32_t*>(cache_policy.data_ptr());
  auto* scratch_state_ptr = static_cast<int32_t*>(scratch_state.data_ptr());
  const SpecCacheState cache_state{
      cache_index_ptr,
      cache_index_ptr + cache_index_stride_1,
      cache_policy_ptr,
      cache_policy_ptr + cache_policy_stride_0,
      cache_index_stride_0,
      ring_hash_size,
      cache_policy_stride_0};
  const SpecMissWorkspace miss_workspace{
      static_cast<int32_t*>(scratch_locs.data_ptr()),
      scratch_state_ptr + scratch_state_stride_0,
      scratch_state_ptr,
      scratch_capacity,
      scratch_state_stride_0,
      num_request_slots};

  auto* copy_bytes = static_cast<uint8_t*>(copy_workspace.data_ptr());
  auto* raw_src = reinterpret_cast<int64_t*>(copy_bytes + copy_layout.raw_src);
  auto* raw_dst = reinterpret_cast<int32_t*>(copy_bytes + copy_layout.raw_dst);
  auto* sorted_src = reinterpret_cast<int64_t*>(copy_bytes + copy_layout.sorted_src);
  auto* sorted_dst = reinterpret_cast<int32_t*>(copy_bytes + copy_layout.sorted_dst);
  auto* copy_offsets = reinterpret_cast<int32_t*>(copy_bytes + copy_layout.offsets);
  auto* req_copy_count = reinterpret_cast<int32_t*>(copy_bytes + copy_layout.req_count);
  auto* global_min = reinterpret_cast<uint64_t*>(copy_bytes + copy_layout.global_min);
  auto* global_max = global_min + 1;
  const auto copy_buckets = spec_copy_buckets(static_cast<int>(bs));
  const auto copy_smem = spec_copy_smem_bytes(copy_buckets, static_cast<int>(bs));
  CHECK_HOST(copy_smem <= 48 * 1024) << copy_smem << ' ' << bs;
  const auto stream = LaunchKernel::resolve_device(device);
  LaunchKernel(dim3(1), 1, stream)(spec_init_copy_span, reinterpret_cast<unsigned long long*>(global_min));
  constexpr int hash_mask = CompactHashPosition<WORKSPACE_CAPACITY>::MASK;
  LaunchKernel(dim3(static_cast<uint32_t>(bs)), kSpecProbeThreads, stream)(
      load_cache_to_device_buffer_spec_gather_kernel<
          kSpecProbeThreads,
          NUM_TOP_K,
          HOT_BUFFER_SIZE,
          ITEM_SIZE_BYTES,
          NUM_STEPS,
          RecordMissPlan,
          PassThroughDeviceLocs,
          LateBoundHostBase,
          WORKSPACE_CAPACITY>,
      static_cast<const int32_t*>(top_k_tokens.data_ptr()),
      static_cast<int32_t*>(device_buffer_tokens.data_ptr()),
      static_cast<const int64_t*>(host_cache_locs.data_ptr()),
      static_cast<int32_t*>(device_buffer_locs.data_ptr()),
      host_cache_k_ptr,
      device_buffer_k.data_ptr(),
      static_cast<int32_t*>(top_k_device_locs.data_ptr()),
      static_cast<const int64_t*>(req_pool_indices.data_ptr()),
      static_cast<const int32_t*>(seq_lens.data_ptr()),
      device_locs_ptr,
      device_locs_stride,
      host_binding_ptr,
      cache_state,
      miss_workspace,
      static_cast<const int32_t*>(num_real_reqs.data_ptr()),
      miss_src_ptr,
      miss_dst_ptr,
      miss_count_ptr,
      buffer_stride_0,
      host_stride,
      top_k_tokens_stride,
      top_k_device_locs_stride,
      plan_stride,
      page_size,
      raw_src,
      raw_dst,
      req_copy_count,
      global_min,
      global_max,
      WORKSPACE_CAPACITY,
      hash_mask);
  LaunchKernel(dim3(static_cast<uint32_t>(bs)), kSpecPlanThreads, stream)(
      spec_bucket_copy_plan,
      req_copy_count,
      global_min,
      global_max,
      raw_src,
      raw_dst,
      sorted_src,
      sorted_dst,
      copy_offsets,
      WORKSPACE_CAPACITY,
      copy_buckets);
  auto commit_stream = stream;
#ifndef USE_ROCM
  cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  CHECK_CUDA(cudaStreamGetCaptureInfo(stream, &capture_status, nullptr));
  SpecCommitOverlap* overlap =
      capture_status == cudaStreamCaptureStatusNone ? spec_commit_overlap(device.device_id) : nullptr;
  if (overlap != nullptr) {
    CHECK_CUDA(cudaEventRecord(overlap->ready, stream));
    CHECK_CUDA(cudaStreamWaitEvent(overlap->stream, overlap->ready, 0));
    commit_stream = overlap->stream;
  }
#endif
  if constexpr (ITEM_SIZE_BYTES % 16 == 0) {
    LaunchKernel(dim3(kSpecCopyCtas), kSpecCopyThreads, stream, static_cast<size_t>(copy_smem))(
        spec_bucketed_copy<true>,
        host_cache_k_ptr,
        host_binding_ptr,
        device_buffer_k.data_ptr(),
        sorted_src,
        sorted_dst,
        copy_offsets,
        static_cast<int>(bs),
        WORKSPACE_CAPACITY,
        copy_buckets,
        static_cast<int64_t>(ITEM_SIZE_BYTES));
  } else {
    LaunchKernel(dim3(kSpecCopyCtas), kSpecCopyThreads, stream, static_cast<size_t>(copy_smem))(
        spec_bucketed_copy<false>,
        host_cache_k_ptr,
        host_binding_ptr,
        device_buffer_k.data_ptr(),
        sorted_src,
        sorted_dst,
        copy_offsets,
        static_cast<int>(bs),
        WORKSPACE_CAPACITY,
        copy_buckets,
        static_cast<int64_t>(ITEM_SIZE_BYTES));
  }

  // Directory update reads the snapshot's scratch rows, not the bytes the copy is writing.
  LaunchKernel(dim3(static_cast<uint32_t>(bs)), 512, commit_stream)(
      load_cache_to_device_buffer_spec_commit_kernel<
          NUM_TOP_K,
          HOT_BUFFER_SIZE,
          ITEM_SIZE_BYTES,
          NUM_STEPS,
          RecordMissPlan,
          USE_PDL,
          LateBoundHostBase,
          WORKSPACE_CAPACITY>,
      static_cast<const int32_t*>(top_k_tokens.data_ptr()),
      static_cast<int32_t*>(top_k_device_locs.data_ptr()),
      static_cast<int32_t*>(device_buffer_tokens.data_ptr()),
      static_cast<int32_t*>(device_buffer_locs.data_ptr()),
      static_cast<const int64_t*>(host_cache_locs.data_ptr()),
      host_cache_k_ptr,
      device_buffer_k.data_ptr(),
      static_cast<const int64_t*>(req_pool_indices.data_ptr()),
      static_cast<const int32_t*>(seq_lens.data_ptr()),
      host_binding_ptr,
      cache_state,
      miss_workspace,
      static_cast<const int32_t*>(num_real_reqs.data_ptr()),
      miss_src_ptr,
      miss_dst_ptr,
      miss_count_ptr,
      top_k_tokens_stride,
      top_k_device_locs_stride,
      buffer_stride_0,
      host_stride,
      plan_stride);
#ifndef USE_ROCM
  if (overlap != nullptr) {
    CHECK_CUDA(cudaEventRecord(overlap->done, commit_stream));
    CHECK_CUDA(cudaStreamWaitEvent(stream, overlap->done, 0));
  }
#endif
}

}  // namespace sglang
