#pragma once

#include <sgl_kernel/tensor.h>  // For TensorMatcher, SymbolicSize, SymbolicDevice
#include <sgl_kernel/utils.h>   // For RuntimeCheck

#include <sgl_kernel/utils.cuh>  // For LaunchKernel, SGL_DEVICE

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include "canary_bindings.cuh"
#include "canary_common.cuh"
#include <cstdint>

namespace sglang {

namespace canary {

// Host only. Use the same mixing function as the stamp, but take the
// independent token sequence and absolute positions from the scheduler.
inline int64_t extend_prefix_host(tvm::ffi::TensorView tokens, int64_t prior, int64_t start) {
  using namespace host;
  SymbolicSize count = {"count"};
  TensorMatcher({count}).with_dtype<int64_t>().with_device<kDLCPU>().verify(tokens);
  const auto* ids = static_cast<const int64_t*>(tokens.data_ptr());
  uint64_t h = static_cast<uint64_t>(prior);
  for (int64_t i = 0; i < count.unwrap(); ++i) {
    h = splitmix64_mix3(h, static_cast<uint64_t>(ids[i]), static_cast<uint64_t>(start) + i);
  }
  return static_cast<int64_t>(h);
}

// One block per request. The chain advances serially, so the block walks the request's rows a tile at a
// time. After the parallel load, thread 0 walks the chain while the block folds any KV fingerprints.
constexpr uint32_t kWriteBlockSize = 128;

struct WriteKernelParams {
  LabelRows labels;

  // Plan tensors.
  const int64_t* write_offsets;
  const int64_t* write_seed_slot_indices;
  const int32_t* write_num_valid_reqs;
  int64_t* observations;
  const int64_t* prefix_lens;

  // Forward inputs, and each entry's label row as the plan resolved it: kUnboundRow when it has
  // none (the head reports it), -1 for an entry to skip.
  const int64_t* input_ids;
  const int64_t* positions;
  const int64_t* out_cache_loc;

  // Pseudo-mode oracle inputs.
  bool enable_write_input_assert;
  const int64_t* expected_input_tokens;
  const int64_t* expected_input_positions;

  // Violation sink (ring + write_index + capacity + kernel_kind bundled in canary_common.cuh).
  ViolationSink violation_sink;

  // Health counters.
  int64_t* slot_run_counter;
  int64_t* kernel_run_counter;

  // Gates the chain-step position assert below. Default-on (1); CanaryManager zeros during the
  // warmup window and flips back in mark_init_finished().
  const int32_t* enable_chain_position_assert;

  // Real-KV sources.
  RealKvSourceHandle sources[kMaxRealKvSources];
  int32_t num_sources;
  RealKvHashMode real_kv_hash_mode;
};

// One tile of a request's rows: what thread 0 chains, read from shared memory.
struct WriteTile {
  int64_t slot[kWriteBlockSize];
  int64_t token[kWriteBlockSize];
  int64_t position[kWriteBlockSize];
  // With enable_write_input_assert.
  int64_t expected_token[kWriteBlockSize];
  int64_t expected_position[kWriteBlockSize];
  // SEAL: the identity the head stamped.
  int64_t stored_token[kWriteBlockSize];
  int64_t stored_position[kWriteBlockSize];
  int64_t stored_chain_hash[kWriteBlockSize];
};

// Thread 0's walk along one request's chain.
struct ChainState {
  uint64_t prefix_hash;
  int64_t prev_position;
  bool assert_position;
  int64_t entries_written;
};

template <bool PAGED, bool SEAL>
SGL_DEVICE void load_tile_row(const WriteKernelParams& p, WriteTile& tile, uint32_t i, int64_t entry_idx) {
  const int64_t slot = p.out_cache_loc[entry_idx];
  tile.slot[i] = slot;
  tile.token[i] = p.input_ids[entry_idx];
  tile.position[i] = p.positions[entry_idx];
  if (p.enable_write_input_assert) {
    tile.expected_token[i] = p.expected_input_tokens[entry_idx];
    tile.expected_position[i] = p.expected_input_positions[entry_idx];
  }
  if constexpr (SEAL) {
    if (slot >= 0) {
      tile.stored_token[i] = canary_load_field<PAGED>(p.labels, slot, kCanaryFieldToken);
      tile.stored_position[i] = canary_load_field<PAGED>(p.labels, slot, kCanaryFieldPosition);
      tile.stored_chain_hash[i] = canary_load_field<PAGED>(p.labels, slot, kCanaryFieldPrefixHash);
    }
  }
}

// The tail's half of a new row's label: a row no longer carrying the identity the
// head stamped was overwritten in between (another chain's head, a stray copy).
SGL_DEVICE FailReason seal_fail_bits(const WriteTile& tile, uint32_t i, int64_t expected_chain_hash) {
  const int64_t token = tile.token[i];
  const int64_t position = tile.position[i];
  const int64_t stored_token = tile.stored_token[i];
  const int64_t stored_position = tile.stored_position[i];
  const int64_t stored_chain_hash = tile.stored_chain_hash[i];
  FailReason fail_reason_bits{};
  if (stored_token != token) {
    fail_reason_bits |= FailReason::kVerifyTokenMismatch;
  }
  if (stored_position != position) {
    fail_reason_bits |= FailReason::kVerifyPositionMismatch;
  }
  if (stored_chain_hash != expected_chain_hash) {
    fail_reason_bits |= FailReason::kVerifyChainHashMismatch;
  }
  return fail_reason_bits;
}

SGL_DEVICE void check_seal(const WriteKernelParams& p, const WriteTile& tile, uint32_t i, int64_t expected_chain_hash) {
  const FailReason fail_reason_bits = seal_fail_bits(tile, i, expected_chain_hash);
  if (fail_reason_bits != FailReason{}) {
    record_violation(
        p.violation_sink,
        ViolationRow{
            /* slot_idx = */ tile.slot[i],
            /* position = */ tile.stored_position[i],
            /* stored_token = */ tile.stored_token[i],
            /* expected_token = */ tile.token[i],
            /* stored_chain_hash = */ tile.stored_chain_hash[i],
            /* expected_aux = */ expected_chain_hash,
            /* fail_reason_bits = */ static_cast<int64_t>(fail_reason_bits),
        });
  }
}

// A required row the plan could not resolve: a new row, or the seed of a request's new rows.
SGL_DEVICE void report_unbound_row(const WriteKernelParams& p, int64_t position, int64_t token, uint64_t prefix_hash) {
  record_violation(
      p.violation_sink,
      ViolationRow{
          /* slot_idx = */ kUnboundRow,
          /* position = */ position,
          /* stored_token = */ token,
          /* expected_token = */ token,
          /* stored_chain_hash = */ static_cast<int64_t>(prefix_hash),
          /* expected_aux = */ 0,
          /* fail_reason_bits = */ static_cast<int64_t>(FailReason::kWriteRowUnbound),
      });
}

// The head's checks of one new row, then its identity.
template <bool PAGED>
SGL_DEVICE void stamp_row(const WriteKernelParams& p, const WriteTile& tile, uint32_t i, ChainState& chain) {
  const int64_t slot = tile.slot[i];
  const int64_t token = tile.token[i];
  const int64_t position = tile.position[i];
  if (p.enable_write_input_assert) {
    const int64_t expected_token = tile.expected_token[i];
    const int64_t expected_position = tile.expected_position[i];
    FailReason mismatch_bits{};
    if (token != expected_token) {
      mismatch_bits |= FailReason::kWriteTokenMismatch;
    }
    if (position != expected_position) {
      mismatch_bits |= FailReason::kWritePositionMismatch;
    }
    if (mismatch_bits != FailReason{}) {
      record_violation(
          p.violation_sink,
          ViolationRow{
              /* slot_idx = */ slot,
              /* position = */ position,
              /* stored_token = */ token,
              /* expected_token = */ expected_token,
              /* stored_chain_hash = */ static_cast<int64_t>(chain.prefix_hash),
              /* expected_aux = expected_position */ expected_position,
              /* fail_reason_bits = */ static_cast<int64_t>(mismatch_bits),
          });
    }
  }

  if (chain.assert_position) {
    const int64_t expected_position_chain = chain.prev_position + 1;
    if (position != expected_position_chain) {
      record_violation(
          p.violation_sink,
          ViolationRow{
              /* slot_idx = */ slot,
              /* position = */ position,
              /* stored_token = */ token,
              /* expected_token = */ token,
              /* stored_chain_hash = */ static_cast<int64_t>(chain.prefix_hash),
              /* expected_aux = expected_position */ expected_position_chain,
              /* fail_reason_bits = */ static_cast<int64_t>(FailReason::kWritePositionMismatch),
          });
    }
    chain.prev_position = position;
  }

  canary_store_field<PAGED>(p.labels, slot, kCanaryFieldToken, token);
  canary_store_field<PAGED>(p.labels, slot, kCanaryFieldPosition, position);
  canary_store_field<PAGED>(p.labels, slot, kCanaryFieldPrefixHash, static_cast<int64_t>(chain.prefix_hash));
  // With no sources, clear the fingerprint in the serial stamp. A fake PD
  // prefix can reuse padding row 0 for every token in a tile.
  if (p.num_sources == 0) {
    canary_store_field<PAGED>(p.labels, slot, kCanaryFieldRealKvHash, 0);
  }
}

// SEAL selects the pass. Without it the kernel writes each new row's whole
// label: identity (token, position, chain link) and the fingerprint of its
// sources, none for the head, so the fingerprint stays unset. The tail seals
// the row instead: it checks the row still carries the identity the head
// stamped, then stores only the fingerprint of the bytes the forward wrote.
// Thread 0 records violations and stores identities in entry order, as a
// serial walk would; only the fingerprints are folded and stored in parallel.
template <bool PAGED, bool SEAL>
__global__ void canary_write_kernel(const WriteKernelParams __grid_constant__ p) {
  __shared__ WriteTile tile;
  const uint32_t r = blockIdx.x;
  const uint32_t t = threadIdx.x;

  // Unconditional kernel_run_counter bump (block 0 is always present).
  if (r == 0 && t == 0) {
    atomicAdd(reinterpret_cast<unsigned long long*>(p.kernel_run_counter), 1ULL);
  }

  const int32_t active = *p.write_num_valid_reqs;
  if (r >= static_cast<uint32_t>(active)) {
    return;
  }

  const int64_t entry_start = p.write_offsets[r];
  const int64_t entry_end = p.write_offsets[r + 1];
  const int64_t entry_count = entry_end - entry_start;
  int64_t* result = p.observations ? p.observations + 2 * r : nullptr;
  if (entry_count <= 0 && !result) {
    return;
  }

  ChainState chain{};
  if (t == 0) {
    const int64_t seed_slot_idx = p.write_seed_slot_indices[r];
    // An unbound seed chains the new rows from the anchor, as compute_slot_hash does for any
    // negative row; the next forward skips their first chain link with it.
    chain.prefix_hash = compute_slot_hash<PAGED>(p.labels, seed_slot_idx);
    // The offsets pass owns initialization. Do not let a skipped producer,
    // an unavailable boundary or a changed seed turn into a final result.
    // Preserve an address failure from the offsets pass. Other incomplete
    // results must clear the seed hash so it cannot be decoded as a reason.
    if (result && result[0] != -1 && result[0] != -3) {
      if (seed_slot_idx == kUnboundRow || p.prefix_lens[r] < 0) {
        result[1] = 0;
        result[0] = -3;
      } else if constexpr (SEAL) {
        if (result[0] == -4 && static_cast<uint64_t>(result[1]) != chain.prefix_hash) {
          result[1] = 0;
          result[0] = -3;
        }
      } else if (result[0] == -2) {
        result[1] = static_cast<int64_t>(chain.prefix_hash);
        result[0] = -4;
      }
    }
    if constexpr (!SEAL) {
      if (seed_slot_idx == kUnboundRow && entry_count > 0) {
        report_unbound_row(p, p.positions[entry_start] - 1, -1, chain.prefix_hash);
      }
    }
    // Assumes eagle topk=1 (linear chain). Under topk>1 target_verify would be a tree and
    // sibling positions share parent.pos+1, breaking this invariant.
    chain.assert_position = (seed_slot_idx >= 0) && (*p.enable_chain_position_assert != 0);
    if (chain.assert_position) {
      chain.prev_position = canary_load_field<PAGED>(p.labels, seed_slot_idx, kCanaryFieldPosition);
    }
  }

  for (int64_t tile_start = 0; tile_start < entry_count; tile_start += kWriteBlockSize) {
    const uint32_t tile_len =
        static_cast<uint32_t>(entry_count - tile_start < kWriteBlockSize ? entry_count - tile_start : kWriteBlockSize);
    if (t < tile_len) {
      load_tile_row<PAGED, SEAL>(p, tile, t, entry_start + tile_start + t);
    }
    __syncthreads();

    // A linked tile can be checked in parallel. Its first row must match the
    // incoming hash; each other row must match the hash of its predecessor.
    // Together these are exactly the serial chain. If any link or identity
    // fails, walk from the original seed to report the same rows in order.
    bool sealed_tile = false;
    if constexpr (SEAL) {
      if (tile_len >= 32) {
        bool needs_walk = false;
        if (t < tile_len) {
          needs_walk = tile.slot[t] < 0 || (t > 0 && tile.slot[t - 1] < 0);
          if (!needs_walk) {
            const uint64_t expected =
                t == 0 ? chain.prefix_hash
                       : splitmix64_mix3(tile.stored_chain_hash[t - 1], tile.token[t - 1], tile.position[t - 1]);
            needs_walk = seal_fail_bits(tile, t, static_cast<int64_t>(expected)) != FailReason{};
          }
        }
        sealed_tile = !__syncthreads_or(needs_walk);
        if (sealed_tile && t == 0) {
          const uint32_t last = tile_len - 1;
          chain.prefix_hash = splitmix64_mix3(tile.stored_chain_hash[last], tile.token[last], tile.position[last]);
          chain.entries_written += tile_len;
        }
      }
    }
    if (t == 0 && !sealed_tile) {
      for (uint32_t i = 0; i < tile_len; ++i) {
        if (tile.slot[i] < 0) {
          if constexpr (!SEAL) {
            if (tile.slot[i] == kUnboundRow) {
              report_unbound_row(p, tile.position[i], tile.token[i], chain.prefix_hash);
            }
          }
          continue;
        }
        ++chain.entries_written;
        if constexpr (SEAL) {
          check_seal(p, tile, i, static_cast<int64_t>(chain.prefix_hash));
        } else {
          stamp_row<PAGED>(p, tile, i, chain);
        }
        chain.prefix_hash = splitmix64_mix3(
            chain.prefix_hash, static_cast<uint64_t>(tile.token[i]), static_cast<uint64_t>(tile.position[i]));
      }
    }

    // No barrier is needed here. The walk uses only the identity fields while the fold writes
    // a separate 64-bit fingerprint. When the walk clears that field itself (including repeated
    // scratch slots in a fake PD prefix), the fold is disabled.
    if ((SEAL || p.num_sources > 0) && t < tile_len && tile.slot[t] >= 0) {
      const int64_t slot = tile.slot[t];
      const uint64_t real_kv_hash = real_kv_fold_sources(p.sources, p.num_sources, slot, p.real_kv_hash_mode);
      canary_store_field<PAGED>(p.labels, slot, kCanaryFieldRealKvHash, static_cast<int64_t>(real_kv_hash));
    }
    // The next tile reuses the shared rows.
    __syncthreads();
  }

  if (t == 0 && result && result[0] == -4) {
    if (chain.entries_written != entry_count) {
      result[1] = 0;
      result[0] = -3;
    } else if constexpr (SEAL) {
      // Read the sealed identity. Rehashing the input would hide a bad stamp.
      if (entry_count > 0) {
        result[1] = static_cast<int64_t>(compute_slot_hash<PAGED>(p.labels, p.out_cache_loc[entry_end - 1]));
      }
      result[0] = p.prefix_lens[r] + entry_count;
    }
  }

  // Each block contributes its non-skipped entry count to slot_run_counter once at exit.
  if (t == 0) {
    atomicAdd(
        reinterpret_cast<unsigned long long*>(p.slot_run_counter),
        static_cast<unsigned long long>(chain.entries_written));
  }
}

// The caller translates out_cache_loc for SWA and uses -1 for skipped entries.
template <bool PAGED, bool SEAL>
void canary_write_step_cuda(
    tvm::ffi::TensorView canary_buf,
    tvm::ffi::TensorView write_offsets,
    tvm::ffi::TensorView write_seed_slot_indices,
    tvm::ffi::TensorView write_num_valid_reqs,
    const tvm::ffi::Optional<tvm::ffi::TensorView> observations,
    const tvm::ffi::Optional<tvm::ffi::TensorView> prefix_lens,
    tvm::ffi::TensorView input_ids,
    tvm::ffi::TensorView positions,
    tvm::ffi::TensorView out_cache_loc,
    int64_t kernel_kind,
    int64_t enable_write_input_assert,
    const tvm::ffi::Optional<tvm::ffi::TensorView> expected_input_tokens,
    const tvm::ffi::Optional<tvm::ffi::TensorView> expected_input_positions,
    tvm::ffi::TensorView violation_ring,
    tvm::ffi::TensorView violation_write_index,
    tvm::ffi::TensorView slot_run_counter,
    tvm::ffi::TensorView kernel_run_counter,
    tvm::ffi::TensorView enable_chain_position_assert,
    tvm::ffi::TensorView real_kv_buf_0,
    tvm::ffi::TensorView real_kv_buf_1,
    tvm::ffi::TensorView real_kv_buf_2,
    tvm::ffi::TensorView real_kv_buf_3,
    tvm::ffi::TensorView real_kv_source_params,
    int64_t num_sources,
    int64_t real_kv_hash_mode) {
  using namespace host;

  SymbolicSize N_write_reqs = {"write_req_capacity"};
  SymbolicSize N_tokens = {"num_tokens_padded"};
  SymbolicDevice device_;
  device_.set_options<kDLGPU>();

  const LabelRows labels = match_label_rows<PAGED>(canary_buf, device_);

  // write_offsets has shape [write_req_capacity + 1]; the length relationship is pinned by the
  // RuntimeCheck below, this matcher pins dtype + device.
  SymbolicSize N_write_offsets = {"write_offsets_len"};
  TensorMatcher({N_write_offsets}).with_dtype<int64_t>().with_device<kDLGPU>(device_).verify(write_offsets);
  TensorMatcher({N_write_reqs}).with_dtype<int64_t>().with_device<kDLGPU>(device_).verify(write_seed_slot_indices);
  TensorMatcher({1}).with_dtype<int32_t>().with_device<kDLGPU>(device_).verify(write_num_valid_reqs);

  TensorMatcher({N_tokens})
      .with_dtype<int64_t>()
      .with_device<kDLGPU>(device_)
      .verify(input_ids)
      .verify(positions)
      .verify(out_cache_loc);
  const bool enable_write_input_assert_bool = (enable_write_input_assert != 0);
  RuntimeCheck(
      enable_write_input_assert_bool == expected_input_tokens.has_value(),
      "canary_write: expected_input_tokens presence must match enable_write_input_assert");
  RuntimeCheck(
      enable_write_input_assert_bool == expected_input_positions.has_value(),
      "canary_write: expected_input_positions presence must match enable_write_input_assert");
  if (enable_write_input_assert_bool) {
    TensorMatcher({N_tokens})
        .with_dtype<int64_t>()
        .with_device<kDLGPU>(device_)
        .verify(expected_input_tokens.value())
        .verify(expected_input_positions.value());
  }

  TensorMatcher({1}).with_dtype<int32_t>().with_device<kDLGPU>(device_).verify(violation_write_index);
  SymbolicSize N_ring = {"ring_capacity"};
  TensorMatcher({N_ring, static_cast<int64_t>(kViolationFields)})
      .with_dtype<int64_t>()
      .with_device<kDLGPU>(device_)
      .verify(violation_ring);
  TensorMatcher({1})
      .with_dtype<int64_t>()
      .with_device<kDLGPU>(device_)
      .verify(slot_run_counter)
      .verify(kernel_run_counter);
  TensorMatcher({1}).with_dtype<int32_t>().with_device<kDLGPU>(device_).verify(enable_chain_position_assert);

  const int32_t write_req_capacity = static_cast<int32_t>(N_write_reqs.unwrap());
  const int32_t ring_capacity = static_cast<int32_t>(N_ring.unwrap());
  const DLDevice device = device_.unwrap();

  RuntimeCheck(
      write_offsets.size(0) == static_cast<int64_t>(write_req_capacity) + 1,
      "canary_write: write_offsets.size(0) must equal write_req_capacity + 1 (",
      static_cast<int64_t>(write_req_capacity) + 1,
      "), got ",
      write_offsets.size(0));

  WriteKernelParams p{};
  RuntimeCheck(observations.has_value() == prefix_lens.has_value(), "missing prefix observation inputs");
  if (observations.has_value()) {
    TensorMatcher({N_write_reqs, 2}).with_dtype<int64_t>().with_device<kDLGPU>(device_).verify(observations.value());
    TensorMatcher({N_write_reqs}).with_dtype<int64_t>().with_device<kDLGPU>(device_).verify(prefix_lens.value());
    p.observations = static_cast<int64_t*>(observations.value().data_ptr());
    p.prefix_lens = static_cast<const int64_t*>(prefix_lens.value().data_ptr());
  }
  p.labels = labels;
  p.write_offsets = static_cast<const int64_t*>(write_offsets.data_ptr());
  p.write_seed_slot_indices = static_cast<const int64_t*>(write_seed_slot_indices.data_ptr());
  p.write_num_valid_reqs = static_cast<const int32_t*>(write_num_valid_reqs.data_ptr());
  p.input_ids = static_cast<const int64_t*>(input_ids.data_ptr());
  p.positions = static_cast<const int64_t*>(positions.data_ptr());
  p.out_cache_loc = static_cast<const int64_t*>(out_cache_loc.data_ptr());
  p.enable_write_input_assert = enable_write_input_assert_bool;
  p.expected_input_tokens =
      enable_write_input_assert_bool ? static_cast<const int64_t*>(expected_input_tokens.value().data_ptr()) : nullptr;
  p.expected_input_positions = enable_write_input_assert_bool
                                   ? static_cast<const int64_t*>(expected_input_positions.value().data_ptr())
                                   : nullptr;
  p.violation_sink.ring = static_cast<int64_t*>(violation_ring.data_ptr());
  p.violation_sink.write_index = static_cast<int32_t*>(violation_write_index.data_ptr());
  p.violation_sink.ring_capacity = ring_capacity;
  p.violation_sink.kernel_kind = static_cast<int32_t>(kernel_kind);
  p.slot_run_counter = static_cast<int64_t*>(slot_run_counter.data_ptr());
  p.kernel_run_counter = static_cast<int64_t*>(kernel_run_counter.data_ptr());
  p.enable_chain_position_assert = static_cast<const int32_t*>(enable_chain_position_assert.data_ptr());

  match_real_kv_sources(
      p.sources,
      {real_kv_buf_0, real_kv_buf_1, real_kv_buf_2, real_kv_buf_3},
      real_kv_source_params,
      num_sources,
      device_);
  p.num_sources = static_cast<int32_t>(num_sources);
  p.real_kv_hash_mode = static_cast<RealKvHashMode>(real_kv_hash_mode);

  // Grid: one block per write req capacity slot; the kernel early-exits on r >= write_num_valid_reqs[0].
  // Always launch at least one block so the unconditional kernel_run_counter bump runs even when capacity
  // == 0.
  const uint32_t grid = write_req_capacity == 0 ? 1u : static_cast<uint32_t>(write_req_capacity);
  LaunchKernel(grid, kWriteBlockSize, device)(canary_write_kernel<PAGED, SEAL>, p);
}

}  // namespace canary

}  // namespace sglang
