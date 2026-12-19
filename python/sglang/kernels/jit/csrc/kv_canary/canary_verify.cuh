#pragma once

#include <sgl_kernel/tensor.h>  // For TensorMatcher, SymbolicSize, SymbolicDevice
#include <sgl_kernel/utils.h>   // For div_ceil, RuntimeCheck

#include <sgl_kernel/utils.cuh>  // For LaunchKernel, SGL_DEVICE
#include <sgl_kernel/warp.cuh>   // For device::warp::reduce_sum

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include "canary_bindings.cuh"
#include "canary_common.cuh"
#include "canary_offsets.cuh"
#include <cstdint>

namespace sglang {

namespace canary {

constexpr uint32_t kVerifyBlockSize = 512;
constexpr uint32_t kPersistentBlocks = 64;

struct VerifyKernelParams {
  // Label rows this launch verifies. Read-only.
  LabelRows labels;

  // Plan tensors.
  const void* verify_slot_indices;
  const int64_t* offsets;
  const int64_t* address_lanes;
  int64_t storage_size;
  int64_t slot_limit;
  int32_t address_page_size;
  bool wide_ids;
  const int64_t* history_offsets;
  int32_t batch_size;
  int32_t token_shift;
  int64_t history_size;
  const int64_t* verify_expected_tokens;
  const int64_t* verify_expected_positions;
  const int64_t* verify_prev_slot_indices;
  const int32_t* verify_num_valid;
  const int32_t* verify_enable;
  int32_t verify_capacity;

  // Violation sink (ring + write_index + capacity + kernel_kind bundled in canary_common.cuh).
  ViolationSink violation_sink;

  // Health counters.
  int64_t* slot_run_counter;
  int64_t* kernel_run_counter;

  // Only the first num_sources handles are bound and read.
  RealKvSourceHandle sources[kMaxRealKvSources];
  int32_t num_sources;
  RealKvHashMode real_kv_hash_mode;
};

// Only a recorded failure at this position can explain an unbound read.
// A pending build, a missing sample or a different position has no reason.
SGL_DEVICE int64_t address_error_at(const int64_t* row, int64_t position) {
  if (row[3] <= 0 || row[3] == INT64_MAX) return 0;
  if ((row[3] >> 8) == position) return row[3] & 0xff;
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    if (j < row[4] && (row[5 + j] >> 8) == position) return row[5 + j] & 0xff;
  }
  return 0;
}

// Physical IDs are the attention input. Lane metadata belongs to this build,
// including the origin of a cropped table and a sticky validation result.
SGL_DEVICE int64_t read_physical_slot(const VerifyKernelParams& p, int lane, int64_t position) {
  const auto* row = p.address_lanes + 8 * lane;
  if (row[3] < 0) return kUnboundRow;
  const int64_t relative = position - row[1];
  const int64_t unit = p.address_page_size;
  if (relative < 0 || row[0] < 0 || row[2] > p.storage_size || relative / unit >= row[2] - row[0]) return kUnboundRow;
  if (address_error_at(row, position)) return kUnboundRow;
  const int64_t index = row[0] + relative / unit;
  const int64_t block = p.wide_ids ? static_cast<const int64_t*>(p.verify_slot_indices)[index]
                                   : static_cast<const int32_t*>(p.verify_slot_indices)[index];
  if (block < 0 || block > (p.slot_limit - 1) / unit) return kUnboundRow;
  const int64_t slot = block * unit + relative % unit;
  return slot > 0 && slot < p.slot_limit ? slot : kUnboundRow;
}

// CHECK_FINGERPRINT: compare each row's fingerprint with its bytes. Off for the head
// pass, which runs before this forward's tail seals the rows it stamped.
template <
    bool CHECK_VERIFY_EXPECTED_TOKEN,
    bool PAGED,
    bool CHECK_FINGERPRINT,
    bool COMPACT,
    bool SKIP_UNKNOWN_STORED_TOKEN>
__global__ void canary_verify_kernel(const VerifyKernelParams __grid_constant__ p) {
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t stride = gridDim.x * blockDim.x;

  if (tid == 0) {
    atomicAdd(reinterpret_cast<unsigned long long*>(p.kernel_run_counter), 1ULL);
  }

  if (*p.verify_enable == 0) {
    return;
  }

  const int32_t active = min(*p.verify_num_valid, p.verify_capacity);

  uint32_t local_active_count = 0;
  for (uint32_t entry_idx = tid; entry_idx < static_cast<uint32_t>(active); entry_idx += stride) {
    ++local_active_count;

    int64_t slot_idx, expected_position, prev_slot_idx;
    int64_t expected_input_id = -1;
    const int64_t* status = nullptr;
    if constexpr (COMPACT) {
      const int32_t lane = find_req_id(p.offsets, p.batch_size, entry_idx);
      const int64_t local = entry_idx - p.offsets[lane];
      status = p.address_lanes + 8 * lane;
      if (status[4] > 3) {
        // Some failed locations are unknown. Do not dereference this
        // lane. Keep the exact count and mark dropped positions as -1.
        if (local < status[4]) {
          const int64_t pos = local < 3 ? status[5 + local] >> 8 : -1;
          const int64_t reason = local < 3 ? status[5 + local] & 0xff : 0;
          record_violation(
              p.violation_sink,
              ViolationRow{
                  kUnboundRow, pos, -1, -1, reason, lane, static_cast<int64_t>(FailReason::kVerifyRowUnbound)});
        }
        continue;
      }
      expected_position = p.verify_expected_positions[lane] + local;
      slot_idx = read_physical_slot(p, lane, expected_position);
      prev_slot_idx =
          local == 0 ? p.verify_prev_slot_indices[lane] : read_physical_slot(p, lane, expected_position - 1);
      if (prev_slot_idx == kUnboundRow) {
        prev_slot_idx = kTokenToKvSlotPadding;  // The predecessor reports its own missing row.
      }
      if constexpr (CHECK_VERIFY_EXPECTED_TOKEN) {
        const int64_t begin = p.history_offsets[lane];
        const int64_t end = p.history_offsets[lane + 1];
        const int64_t pos = expected_position + p.token_shift;
        if (begin >= 0 && end <= p.history_size && pos >= 0 && pos < end - begin) {
          expected_input_id = p.verify_expected_tokens[begin + pos];
        }
      }
    } else {
      slot_idx = static_cast<const int64_t*>(p.verify_slot_indices)[entry_idx];
      expected_position = p.verify_expected_positions[entry_idx];
      prev_slot_idx = p.verify_prev_slot_indices[entry_idx];
      if constexpr (CHECK_VERIFY_EXPECTED_TOKEN) {
        expected_input_id = p.verify_expected_tokens[entry_idx];
      }
    }

    // A sweep entry whose window row was evicted.
    if (slot_idx == kTokenToKvSlotPadding) {
      continue;
    }
    // A required row the plan could not resolve: nothing to read, so report it.
    // Every other row, the padding row 0 included, is checked.
    if (slot_idx < 0 || slot_idx >= p.slot_limit || prev_slot_idx < -1 || prev_slot_idx >= p.slot_limit) {
      record_violation(
          p.violation_sink,
          ViolationRow{
              /* slot_idx = */ slot_idx,
              /* position = */ expected_position,
              /* stored_token = */ -1,
              /* expected_token = */ expected_input_id,
              // No stored label. Use the empty hash word for the exact address error.
              /* stored_chain_hash = */ COMPACT ? address_error_at(status, expected_position) : 0,
              /* expected_aux = */ prev_slot_idx,
              /* fail_reason_bits = */ static_cast<int64_t>(FailReason::kVerifyRowUnbound),
          });
      continue;
    }

    const int64_t stored_token = canary_load_field<PAGED>(p.labels, slot_idx, kCanaryFieldToken);
    const int64_t stored_position = canary_load_field<PAGED>(p.labels, slot_idx, kCanaryFieldPosition);
    const int64_t stored_chain_hash = canary_load_field<PAGED>(p.labels, slot_idx, kCanaryFieldPrefixHash);

    const bool prev_reachable = (prev_slot_idx != kTokenToKvSlotPadding);
    const int64_t expected_chain_hash =
        prev_reachable ? static_cast<int64_t>(compute_slot_hash<PAGED>(p.labels, prev_slot_idx)) : stored_chain_hash;

    FailReason fail_reason_bits{};
    if (prev_reachable && stored_chain_hash != expected_chain_hash) {
      fail_reason_bits |= FailReason::kVerifyChainHashMismatch;
    }
    if constexpr (CHECK_VERIFY_EXPECTED_TOKEN) {
      const bool guessed = SKIP_UNKNOWN_STORED_TOKEN && stored_token == kUnknownToken;
      if (expected_input_id != kUnknownToken && !guessed && stored_token != expected_input_id) {
        fail_reason_bits |= FailReason::kVerifyTokenMismatch;
      }
    }
    if (stored_position != expected_position) {
      fail_reason_bits |= FailReason::kVerifyPositionMismatch;
    }
    if constexpr (CHECK_FINGERPRINT) {
      const int64_t stored_real_kv_hash = canary_load_field<PAGED>(p.labels, slot_idx, kCanaryFieldRealKvHash);
      const int64_t expected_real_kv_hash =
          static_cast<int64_t>(real_kv_fold_sources(p.sources, p.num_sources, slot_idx, p.real_kv_hash_mode));
      if (stored_real_kv_hash != expected_real_kv_hash) {
        fail_reason_bits |= FailReason::kVerifyRealKvHashMismatch;
      }
    }

    if (fail_reason_bits != FailReason{}) {
      record_violation(
          p.violation_sink,
          ViolationRow{
              /* slot_idx = */ slot_idx,
              /* position = */ stored_position,
              /* stored_token = */ stored_token,
              /* expected_token = */ expected_input_id,
              /* stored_chain_hash = */ stored_chain_hash,
              /* expected_aux = */ expected_chain_hash,
              /* fail_reason_bits = */ static_cast<int64_t>(fail_reason_bits),
          });
    }
  }

  // Warp-size-agnostic reduction: device::warp::reduce_sum performs a width-kWarpThreads (32) xor
  // all-reduce, so each 32-lane sub-group gets its own total with its own lane-0 leader. Correct on
  // both CUDA (warp=32) and ROCm wave64 (two 32-lane sub-groups per wavefront); a hand-rolled
  // __shfl_down over the full wavefront would cross the 32-lane boundary on wave64.
  const uint32_t warp_active_count = device::warp::reduce_sum<device::kWarpThreads>(local_active_count);
  const bool is_subgroup_leader = (threadIdx.x % device::kWarpThreads) == 0u;
  if (is_subgroup_leader && warp_active_count != 0u) {
    atomicAdd(
        reinterpret_cast<unsigned long long*>(p.slot_run_counter), static_cast<unsigned long long>(warp_active_count));
  }
}

template <
    bool CHECK_VERIFY_EXPECTED_TOKEN,
    bool PAGED,
    bool CHECK_FINGERPRINT,
    bool COMPACT,
    bool SKIP_UNKNOWN_STORED_TOKEN>
struct CanaryVerifyKernel {
  static void
  run(tvm::ffi::TensorView canary_buf,
      tvm::ffi::TensorView verify_slot_indices,
      tvm::ffi::TensorView verify_expected_tokens,
      tvm::ffi::TensorView verify_expected_positions,
      tvm::ffi::TensorView verify_prev_slot_indices,
      tvm::ffi::Optional<tvm::ffi::TensorView> offsets,
      tvm::ffi::Optional<tvm::ffi::TensorView> history_offsets,
      int32_t token_shift,
      tvm::ffi::Optional<tvm::ffi::TensorView> address_lanes,
      int32_t address_page_size,
      bool wide_ids,
      int32_t reference_limit,
      tvm::ffi::TensorView verify_num_valid,
      tvm::ffi::TensorView verify_enable,
      int64_t kernel_kind,
      tvm::ffi::TensorView violation_ring,
      tvm::ffi::TensorView violation_write_index,
      tvm::ffi::TensorView slot_run_counter,
      tvm::ffi::TensorView kernel_run_counter,
      tvm::ffi::TensorView real_kv_buf_0,
      tvm::ffi::TensorView real_kv_buf_1,
      tvm::ffi::TensorView real_kv_buf_2,
      tvm::ffi::TensorView real_kv_buf_3,
      tvm::ffi::TensorView real_kv_source_params,
      int64_t num_sources,
      int64_t real_kv_hash_mode) {
    using namespace host;

    SymbolicSize N_verify = {"verify_capacity"};
    SymbolicDevice device_;
    device_.set_options<kDLGPU>();

    const LabelRows labels = match_label_rows<PAGED>(canary_buf, device_);

    if constexpr (COMPACT) {
      SymbolicSize lanes = {"lanes"};
      SymbolicSize boundaries = {"boundaries"};
      SymbolicSize history = {"history"};
      RuntimeCheck(offsets.has_value() && history_offsets.has_value(), "missing compact offsets");
      RuntimeCheck(address_lanes.has_value(), "missing prepared physical addresses");
      {
        RuntimeCheck(address_page_size > 0 && reference_limit > 0, "invalid physical read bounds");
        TensorMatcher({lanes, 8}).with_dtype<int64_t>().with_device<kDLGPU>(device_).verify(address_lanes.value());
      }
      if (wide_ids) {
        TensorMatcher({N_verify}).with_dtype<int64_t>().with_device<kDLGPU>(device_).verify(verify_slot_indices);
      } else {
        TensorMatcher({N_verify}).with_dtype<int32_t>().with_device<kDLGPU>(device_).verify(verify_slot_indices);
      }
      TensorMatcher({lanes})
          .with_dtype<int64_t>()
          .with_device<kDLGPU>(device_)
          .verify(verify_expected_positions)
          .verify(verify_prev_slot_indices);
      TensorMatcher({boundaries})
          .with_dtype<int64_t>()
          .with_device<kDLGPU>(device_)
          .verify(offsets.value())
          .verify(history_offsets.value());
      TensorMatcher({history}).with_dtype<int64_t>().with_device<kDLGPU>(device_).verify(verify_expected_tokens);
      RuntimeCheck(lanes.unwrap() > 0 && boundaries.unwrap() == lanes.unwrap() + 1, "invalid compact offsets");
    } else {
      TensorMatcher({N_verify})
          .with_dtype<int64_t>()
          .with_device<kDLGPU>(device_)
          .verify(verify_slot_indices)
          .verify(verify_expected_tokens)
          .verify(verify_expected_positions)
          .verify(verify_prev_slot_indices);
    }
    RuntimeCheck(address_lanes.has_value() || N_verify.unwrap() <= INT32_MAX, "verification count exceeds int32");
    TensorMatcher({1}).with_dtype<int32_t>().with_device<kDLGPU>(device_).verify(verify_num_valid);
    TensorMatcher({1}).with_dtype<int32_t>().with_device<kDLGPU>(device_).verify(verify_enable);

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

    const int32_t verify_capacity = static_cast<int32_t>(N_verify.unwrap());
    const int32_t ring_capacity = static_cast<int32_t>(N_ring.unwrap());
    const DLDevice device = device_.unwrap();

    VerifyKernelParams p{};
    p.labels = labels;
    p.slot_limit = canary_buf.size(0) * canary_buf.size(1);
    p.verify_slot_indices = verify_slot_indices.data_ptr();
    if constexpr (COMPACT) {
      p.offsets = static_cast<const int64_t*>(offsets.value().data_ptr());
      p.history_offsets = static_cast<const int64_t*>(history_offsets.value().data_ptr());
      p.batch_size = static_cast<int32_t>(verify_expected_positions.shape()[0]);
      p.token_shift = token_shift;
      p.history_size = verify_expected_tokens.shape()[0];
    }
    p.verify_expected_tokens = static_cast<const int64_t*>(verify_expected_tokens.data_ptr());
    p.verify_expected_positions = static_cast<const int64_t*>(verify_expected_positions.data_ptr());
    p.verify_prev_slot_indices = static_cast<const int64_t*>(verify_prev_slot_indices.data_ptr());
    p.verify_num_valid = static_cast<const int32_t*>(verify_num_valid.data_ptr());
    p.verify_enable = static_cast<const int32_t*>(verify_enable.data_ptr());
    p.verify_capacity = address_lanes.has_value() ? reference_limit : verify_capacity;
    if (address_lanes.has_value()) {
      p.address_lanes = static_cast<const int64_t*>(address_lanes.value().data_ptr());
      p.storage_size = N_verify.unwrap();
      p.address_page_size = address_page_size;
      p.wide_ids = wide_ids;
    }
    p.violation_sink.ring = static_cast<int64_t*>(violation_ring.data_ptr());
    p.violation_sink.write_index = static_cast<int32_t*>(violation_write_index.data_ptr());
    p.violation_sink.ring_capacity = ring_capacity;
    p.violation_sink.kernel_kind = static_cast<int32_t>(kernel_kind);
    p.slot_run_counter = static_cast<int64_t*>(slot_run_counter.data_ptr());
    p.kernel_run_counter = static_cast<int64_t*>(kernel_run_counter.data_ptr());

    match_real_kv_sources(
        p.sources,
        {real_kv_buf_0, real_kv_buf_1, real_kv_buf_2, real_kv_buf_3},
        real_kv_source_params,
        num_sources,
        device_);
    p.num_sources = static_cast<int32_t>(num_sources);
    p.real_kv_hash_mode = static_cast<RealKvHashMode>(real_kv_hash_mode);

    const uint32_t grid = kPersistentBlocks;
    LaunchKernel(grid, kVerifyBlockSize, device)(
        canary_verify_kernel<CHECK_VERIFY_EXPECTED_TOKEN, PAGED, CHECK_FINGERPRINT, COMPACT, SKIP_UNKNOWN_STORED_TOKEN>,
        p);
  }
};

}  // namespace canary

}  // namespace sglang
