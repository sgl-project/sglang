#pragma once

#include <sgl_kernel/tensor.h>  // For TensorMatcher, SymbolicSize, SymbolicDevice
#include <sgl_kernel/utils.h>   // For RuntimeCheck

#include <sgl_kernel/utils.cuh>  // For LaunchKernel, SGL_DEVICE

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include "canary_common.cuh"
#include "canary_label_rows.cuh"
#include <cstdint>

namespace sglang {

namespace canary {

// One block per request. The chain advances serially, so the block walks the request's rows a tile at a
// time: every thread loads a tile row, thread 0 chains the tile from shared memory, and every thread
// then folds and stores its row's fingerprint.
constexpr uint32_t kWriteBlockSize = 128;

struct WriteKernelParams {
  LabelRows labels;

  // Plan tensors.
  const int64_t* write_offsets;
  const int64_t* write_seed_slot_indices;
  const int32_t* write_num_valid_reqs;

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
  uint64_t prev_hash;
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
      tile.stored_chain_hash[i] = canary_load_field<PAGED>(p.labels, slot, kCanaryFieldPrevHash);
    }
  }
}

// The tail's half of a new row's label: a row no longer carrying the identity the
// head stamped was overwritten in between (another chain's head, a stray copy).
SGL_DEVICE void check_seal(const WriteKernelParams& p, const WriteTile& tile, uint32_t i, int64_t expected_chain_hash) {
  const int64_t slot = tile.slot[i];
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
  if (fail_reason_bits != FailReason{}) {
    record_violation(
        p.violation_sink,
        ViolationRow{
            /* slot_idx = */ slot,
            /* position = */ stored_position,
            /* stored_token = */ stored_token,
            /* expected_token = */ token,
            /* stored_chain_hash = */ stored_chain_hash,
            /* expected_aux = */ expected_chain_hash,
            /* fail_reason_bits = */ static_cast<int64_t>(fail_reason_bits),
        });
  }
}

// A required row the plan could not resolve: a new row, or the seed of a request's new rows.
SGL_DEVICE void report_unbound_row(const WriteKernelParams& p, int64_t position, int64_t token, uint64_t prev_hash) {
  record_violation(
      p.violation_sink,
      ViolationRow{
          /* slot_idx = */ kUnboundRow,
          /* position = */ position,
          /* stored_token = */ token,
          /* expected_token = */ token,
          /* stored_chain_hash = */ static_cast<int64_t>(prev_hash),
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
              /* stored_chain_hash = */ static_cast<int64_t>(chain.prev_hash),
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
              /* stored_chain_hash = */ static_cast<int64_t>(chain.prev_hash),
              /* expected_aux = expected_position */ expected_position_chain,
              /* fail_reason_bits = */ static_cast<int64_t>(FailReason::kWritePositionMismatch),
          });
    }
    chain.prev_position = position;
  }

  canary_store_field<PAGED>(p.labels, slot, kCanaryFieldToken, token);
  canary_store_field<PAGED>(p.labels, slot, kCanaryFieldPosition, position);
  canary_store_field<PAGED>(p.labels, slot, kCanaryFieldPrevHash, static_cast<int64_t>(chain.prev_hash));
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
  if (entry_count <= 0) {
    return;
  }

  ChainState chain{};
  if (t == 0) {
    const int64_t seed_slot_idx = p.write_seed_slot_indices[r];
    // An unbound seed chains the new rows from the anchor, as compute_slot_hash does for any
    // negative row; the next forward skips their first chain link with it.
    chain.prev_hash = compute_slot_hash<PAGED>(p.labels, seed_slot_idx);
    if constexpr (!SEAL) {
      if (seed_slot_idx == kUnboundRow) {
        report_unbound_row(p, p.positions[entry_start] - 1, -1, chain.prev_hash);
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

    if (t == 0) {
      for (uint32_t i = 0; i < tile_len; ++i) {
        if (tile.slot[i] < 0) {
          if constexpr (!SEAL) {
            if (tile.slot[i] == kUnboundRow) {
              report_unbound_row(p, tile.position[i], tile.token[i], chain.prev_hash);
            }
          }
          continue;
        }
        ++chain.entries_written;
        if constexpr (SEAL) {
          check_seal(p, tile, i, static_cast<int64_t>(chain.prev_hash));
        } else {
          stamp_row<PAGED>(p, tile, i, chain);
        }
        chain.prev_hash = splitmix64_mix3(
            chain.prev_hash, static_cast<uint64_t>(tile.token[i]), static_cast<uint64_t>(tile.position[i]));
      }
    }

    if (t < tile_len && tile.slot[t] >= 0) {
      const int64_t slot = tile.slot[t];
      const uint64_t real_kv_hash = real_kv_fold_sources(p.sources, p.num_sources, slot, p.real_kv_hash_mode);
      canary_store_field<PAGED>(p.labels, slot, kCanaryFieldRealKvHash, static_cast<int64_t>(real_kv_hash));
    }
    // The next tile reuses the shared rows.
    __syncthreads();
  }

  // Each block contributes its non-skipped entry count to slot_run_counter once at exit.
  if (t == 0) {
    atomicAdd(
        reinterpret_cast<unsigned long long*>(p.slot_run_counter),
        static_cast<unsigned long long>(chain.entries_written));
  }
}

// API source of truth: docstring of canary_write_step in python/sglang/kernels/ops/kv_canary/write.py.
//
// ABI notes (same as verify):
// - real_kv_buf_0 .. real_kv_buf_3 are 4 fixed uint8 tensor slots.
// - real_kv_source_params is a CPU int32 [kMaxRealKvSources, kRealKvSourceFieldsPerEntry] table of
//   (page_size, num_bytes_per_token, read_bytes, num_segments, segment_stride_bytes).
// - out_cache_loc is caller-pre-translated for SWA groups; -1 entries mark skip. The kernel does not
//   consult any LUT.
template <bool PAGED, bool SEAL>
void canary_write_step_cuda(
    tvm::ffi::TensorView canary_buf,
    tvm::ffi::TensorView write_offsets,
    tvm::ffi::TensorView write_seed_slot_indices,
    tvm::ffi::TensorView write_num_valid_reqs,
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

  SymbolicSize N_real_kv_rows_0 = {"real_kv_rows_0"};
  SymbolicSize N_real_kv_cols_0 = {"real_kv_cols_0"};
  TensorMatcher({N_real_kv_rows_0, N_real_kv_cols_0})
      .with_strides({-1, 1})
      .with_dtype<uint8_t>()
      .with_device<kDLGPU>(device_)
      .verify(real_kv_buf_0);
  SymbolicSize N_real_kv_rows_1 = {"real_kv_rows_1"};
  SymbolicSize N_real_kv_cols_1 = {"real_kv_cols_1"};
  TensorMatcher({N_real_kv_rows_1, N_real_kv_cols_1})
      .with_strides({-1, 1})
      .with_dtype<uint8_t>()
      .with_device<kDLGPU>(device_)
      .verify(real_kv_buf_1);
  SymbolicSize N_real_kv_rows_2 = {"real_kv_rows_2"};
  SymbolicSize N_real_kv_cols_2 = {"real_kv_cols_2"};
  TensorMatcher({N_real_kv_rows_2, N_real_kv_cols_2})
      .with_strides({-1, 1})
      .with_dtype<uint8_t>()
      .with_device<kDLGPU>(device_)
      .verify(real_kv_buf_2);
  SymbolicSize N_real_kv_rows_3 = {"real_kv_rows_3"};
  SymbolicSize N_real_kv_cols_3 = {"real_kv_cols_3"};
  TensorMatcher({N_real_kv_rows_3, N_real_kv_cols_3})
      .with_strides({-1, 1})
      .with_dtype<uint8_t>()
      .with_device<kDLGPU>(device_)
      .verify(real_kv_buf_3);
  TensorMatcher({static_cast<int64_t>(kMaxRealKvSources), static_cast<int64_t>(kRealKvSourceFieldsPerEntry)})
      .with_dtype<int32_t>()
      .with_device<kDLCPU>()
      .verify(real_kv_source_params);

  const int32_t write_req_capacity = static_cast<int32_t>(N_write_reqs.unwrap());
  const int32_t ring_capacity = static_cast<int32_t>(N_ring.unwrap());
  const DLDevice device = device_.unwrap();

  RuntimeCheck(
      write_offsets.size(0) == static_cast<int64_t>(write_req_capacity) + 1,
      "canary_write: write_offsets.size(0) must equal write_req_capacity + 1 (",
      static_cast<int64_t>(write_req_capacity) + 1,
      "), got ",
      write_offsets.size(0));
  RuntimeCheck(
      num_sources >= 0 && num_sources <= static_cast<int64_t>(kMaxRealKvSources),
      "canary_write: num_sources must be in [0, ",
      static_cast<int64_t>(kMaxRealKvSources),
      "], got ",
      num_sources);

  WriteKernelParams p{};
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

  const int32_t* params = static_cast<const int32_t*>(real_kv_source_params.data_ptr());
  tvm::ffi::TensorView source_bufs[kMaxRealKvSources] = {real_kv_buf_0, real_kv_buf_1, real_kv_buf_2, real_kv_buf_3};
  for (int s = 0; s < kMaxRealKvSources; ++s) {
    const int32_t* source_params = params + s * kRealKvSourceFieldsPerEntry;
    p.sources[s].tensor = static_cast<const uint8_t*>(source_bufs[s].data_ptr());
    p.sources[s].row_stride_bytes = source_bufs[s].stride(0);
    p.sources[s].segment_stride_bytes = source_params[kRealKvSourceFieldSegmentStrideBytes];
    p.sources[s].page_size = source_params[kRealKvSourceFieldPageSize];
    p.sources[s].num_bytes_per_token = source_params[kRealKvSourceFieldNumBytesPerToken];
    p.sources[s].read_bytes = source_params[kRealKvSourceFieldReadBytes];
    p.sources[s].num_segments = source_params[kRealKvSourceFieldNumSegments];
  }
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
