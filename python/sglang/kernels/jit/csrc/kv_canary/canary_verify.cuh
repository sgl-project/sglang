#pragma once

#include <sgl_kernel/tensor.h>  // For TensorMatcher, SymbolicSize, SymbolicDevice
#include <sgl_kernel/utils.h>   // For div_ceil, RuntimeCheck

#include <sgl_kernel/utils.cuh>  // For LaunchKernel, SGL_DEVICE
#include <sgl_kernel/warp.cuh>   // For device::warp::reduce_sum

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include "canary_common.cuh"
#include "canary_label_rows.cuh"
#include <cstdint>

namespace sglang {

namespace canary {

constexpr uint32_t kVerifyBlockSize = 512;
constexpr uint32_t kPersistentBlocks = 64;

struct VerifyKernelParams {
  // Label rows this launch verifies. Read-only.
  LabelRows labels;

  // Plan tensors.
  const int64_t* verify_slot_indices;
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

  // Real-KV sources (fixed-size ABI; padding slots have read_bytes = 0).
  RealKvSourceHandle sources[kMaxRealKvSources];
  int32_t num_sources;
  RealKvHashMode real_kv_hash_mode;
};

// CHECK_FINGERPRINT: compare each row's fingerprint with its bytes. Off for the head
// pass, which runs before this forward's tail seals the rows it stamped.
// SKIP_UNKNOWN_STORED_TOKEN: a row whose label records its token as unknown is not
// compared with the request's token. Only a manager whose rows can hold its draft's
// own guesses (multi-layer EAGLE's later steps) labels rows so; everywhere else an
// unknown stored token against a known expected one is a mismatch.
template <bool CHECK_VERIFY_EXPECTED_TOKEN, bool PAGED, bool CHECK_FINGERPRINT, bool SKIP_UNKNOWN_STORED_TOKEN>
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

    const int64_t slot_idx = p.verify_slot_indices[entry_idx];
    const int64_t expected_position = p.verify_expected_positions[entry_idx];
    const int64_t prev_slot_idx = p.verify_prev_slot_indices[entry_idx];
    int64_t expected_input_id = -1;
    if constexpr (CHECK_VERIFY_EXPECTED_TOKEN) {
      expected_input_id = p.verify_expected_tokens[entry_idx];
    }

    // A required row the plan could not resolve: nothing to read, so report it.
    // Every other row, the padding row 0 included, is checked.
    if (slot_idx == kUnboundRow) {
      record_violation(
          p.violation_sink,
          ViolationRow{
              /* slot_idx = */ slot_idx,
              /* position = */ expected_position,
              /* stored_token = */ -1,
              /* expected_token = */ expected_input_id,
              /* stored_chain_hash = */ 0,
              /* expected_aux = */ prev_slot_idx,
              /* fail_reason_bits = */ static_cast<int64_t>(FailReason::kVerifyRowUnbound),
          });
      continue;
    }

    const int64_t stored_token = canary_load_field<PAGED>(p.labels, slot_idx, kCanaryFieldToken);
    const int64_t stored_position = canary_load_field<PAGED>(p.labels, slot_idx, kCanaryFieldPosition);
    const int64_t stored_chain_hash = canary_load_field<PAGED>(p.labels, slot_idx, kCanaryFieldPrevHash);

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

// API source of truth: docstring of canary_verify_step in python/sglang/kernels/ops/kv_canary/verify.py.
//
// ABI notes:
// - real_kv_buf_0 .. real_kv_buf_3 are 4 fixed uint8 tensor slots. Unused slots are dummy 1-byte tensors;
//   the host wrapper leaves their parameters zero.
// - real_kv_source_params is a CPU int32 tensor of shape [kMaxRealKvSources, kRealKvSourceFieldsPerEntry]:
//   per-source (page_size, num_bytes_per_token, read_bytes, num_segments, segment_stride_bytes). Lives on
//   CPU because the host wrapper materializes it from a tuple of Python dataclasses.
// - num_sources is passed as int64 (tvm-ffi scalar convention) but always in [0, kMaxRealKvSources].
template <bool CHECK_VERIFY_EXPECTED_TOKEN, bool PAGED, bool CHECK_FINGERPRINT, bool SKIP_UNKNOWN_STORED_TOKEN>
struct CanaryVerifyKernel {
  static void
  run(tvm::ffi::TensorView canary_buf,
      tvm::ffi::TensorView verify_slot_indices,
      tvm::ffi::TensorView verify_expected_tokens,
      tvm::ffi::TensorView verify_expected_positions,
      tvm::ffi::TensorView verify_prev_slot_indices,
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

    TensorMatcher({N_verify})
        .with_dtype<int64_t>()
        .with_device<kDLGPU>(device_)
        .verify(verify_slot_indices)
        .verify(verify_expected_tokens)
        .verify(verify_expected_positions)
        .verify(verify_prev_slot_indices);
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

    // Real-KV source buffers are 2-D uint8 (any shape); dim 1 carries the row-stride in bytes. They live on
    // CUDA. real_kv_source_params is a small CPU int32 table of length kMaxRealKvSources * 3.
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

    const int32_t verify_capacity = static_cast<int32_t>(N_verify.unwrap());
    const int32_t ring_capacity = static_cast<int32_t>(N_ring.unwrap());
    const DLDevice device = device_.unwrap();

    RuntimeCheck(
        num_sources >= 0 && num_sources <= static_cast<int64_t>(kMaxRealKvSources),
        "canary_verify: num_sources must be in [0, ",
        static_cast<int64_t>(kMaxRealKvSources),
        "], got ",
        num_sources);

    VerifyKernelParams p{};
    p.labels = labels;
    p.verify_slot_indices = static_cast<const int64_t*>(verify_slot_indices.data_ptr());
    p.verify_expected_tokens = static_cast<const int64_t*>(verify_expected_tokens.data_ptr());
    p.verify_expected_positions = static_cast<const int64_t*>(verify_expected_positions.data_ptr());
    p.verify_prev_slot_indices = static_cast<const int64_t*>(verify_prev_slot_indices.data_ptr());
    p.verify_num_valid = static_cast<const int32_t*>(verify_num_valid.data_ptr());
    p.verify_enable = static_cast<const int32_t*>(verify_enable.data_ptr());
    p.verify_capacity = verify_capacity;
    p.violation_sink.ring = static_cast<int64_t*>(violation_ring.data_ptr());
    p.violation_sink.write_index = static_cast<int32_t*>(violation_write_index.data_ptr());
    p.violation_sink.ring_capacity = ring_capacity;
    p.violation_sink.kernel_kind = static_cast<int32_t>(kernel_kind);
    p.slot_run_counter = static_cast<int64_t*>(slot_run_counter.data_ptr());
    p.kernel_run_counter = static_cast<int64_t*>(kernel_run_counter.data_ptr());

    // Materialize the source handle array on the host. The CPU param tensor carries the per-source ints.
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

    const uint32_t grid = kPersistentBlocks;
    LaunchKernel(grid, kVerifyBlockSize, device)(
        canary_verify_kernel<CHECK_VERIFY_EXPECTED_TOKEN, PAGED, CHECK_FINGERPRINT, SKIP_UNKNOWN_STORED_TOKEN>, p);
  }
};

}  // namespace canary

}  // namespace sglang
