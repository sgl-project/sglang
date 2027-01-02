// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// SCALA transfer primitives: batched pinned<->device byte copies and the
// READY/CONSUMED stream mem-ops that hand an arena between the transfer stream
// and the compute stream. Host-side only (cudaMemcpyBatchAsync and
// cuStreamBatchMemOp); there is no device kernel in this module.
//
// Arena ownership is a two-value handshake on one device word per state slot:
//   kConsumed  compute is finished with the arena; the transfer stream owns it.
//   kReady     the transfer stream has filled the arena; compute owns it.
// Writeback and the next fill are issued on the same arena stream, so D2H(l)
// precedes H2D(l+2) by stream FIFO order alone; a third value would be written
// and never waited on.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <limits>
#include <utility>
#include <vector>

#if !defined(CUDART_VERSION) || CUDART_VERSION < 12080
#error "SCALA batched KV transfer requires a CUDA 12.8 or newer toolkit"
#endif

namespace sglang {

struct ScalaTransfer {
  using TensorMatcher = host::TensorMatcher;

  static constexpr uint32_t kConsumed = 0;
  static constexpr uint32_t kReady = 1;

  // --- driver entry points -------------------------------------------------

  static auto batch_mem_op_fn() -> PFN_cuStreamBatchMemOp_v11070 {
    static const auto fn = [] {
      void* sym = nullptr;
      cudaDriverEntryPointQueryResult status;
      host::RuntimeDeviceCheck(
          cudaGetDriverEntryPointByVersion("cuStreamBatchMemOp", &sym, 11070, cudaEnableDefault, &status));
      host::RuntimeCheck(status == cudaDriverEntryPointSuccess && sym != nullptr, "cuStreamBatchMemOp unavailable");
      return reinterpret_cast<PFN_cuStreamBatchMemOp_v11070>(sym);
    }();
    return fn;
  }

  static void driver_check(CUresult result, const char* operation) {
    if (result == CUDA_SUCCESS) return;
    host::RuntimeCheck(false, operation, " failed with CUresult ", static_cast<int>(result));
  }

  static auto stream_of(DLDevice device) -> cudaStream_t {
    return static_cast<cudaStream_t>(::TVMFFIEnvGetStream(device.device_type, device.device_id));
  }

  // --- state words -----------------------------------------------------------

  static auto state_word(const tvm::ffi::TensorView state, int64_t arena) -> uint32_t* {
    TensorMatcher({-1}).with_dtype<uint32_t>().with_device<kDLGPU>().verify(state);
    host::RuntimeCheck(state.numel() > 0, "SCALA arena state must contain words");
    host::RuntimeCheck(arena >= 0 && arena < state.numel(), "SCALA arena index ", arena, " is out of bounds");
    return static_cast<uint32_t*>(state.data_ptr()) + arena;
  }

  static auto checked_u32(int64_t value) -> uint32_t {
    host::RuntimeCheck(
        value >= 0 && value <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
        "SCALA state value must fit uint32");
    return static_cast<uint32_t>(value);
  }

  static void wait_value32(cudaStream_t stream, uint32_t* address, uint32_t value) {
    CUstreamBatchMemOpParams parameter{};
    parameter.waitValue.operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
    parameter.waitValue.address = reinterpret_cast<CUdeviceptr>(address);
    parameter.waitValue.value = value;
    parameter.waitValue.flags = CU_STREAM_WAIT_VALUE_EQ;
    driver_check(
        batch_mem_op_fn()(reinterpret_cast<CUstream>(stream), 1, &parameter, 0), "cuStreamBatchMemOp(wait_value32)");
  }

  static void write_value32(cudaStream_t stream, uint32_t* address, uint32_t value) {
    CUstreamBatchMemOpParams parameter{};
    parameter.writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
    parameter.writeValue.address = reinterpret_cast<CUdeviceptr>(address);
    parameter.writeValue.value = value;
    parameter.writeValue.flags = CU_STREAM_WRITE_VALUE_DEFAULT;
    driver_check(
        batch_mem_op_fn()(reinterpret_cast<CUstream>(stream), 1, &parameter, 0), "cuStreamBatchMemOp(write_value32)");
  }

  static void write_then_wait_value32(cudaStream_t stream, uint32_t* address, uint32_t write, uint32_t wait) {
    CUstreamBatchMemOpParams parameters[2]{};
    parameters[0].writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
    parameters[0].writeValue.address = reinterpret_cast<CUdeviceptr>(address);
    parameters[0].writeValue.value = write;
    parameters[0].writeValue.flags = CU_STREAM_WRITE_VALUE_DEFAULT;
    parameters[1].waitValue.operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
    parameters[1].waitValue.address = reinterpret_cast<CUdeviceptr>(address);
    parameters[1].waitValue.value = wait;
    parameters[1].waitValue.flags = CU_STREAM_WAIT_VALUE_EQ;
    driver_check(
        batch_mem_op_fn()(reinterpret_cast<CUstream>(stream), 2, parameters, 0),
        "cuStreamBatchMemOp(write_then_wait_value32)");
  }

  // Python entry points (exported through load_jit wrappers).

  static void stream_wait_value32(const tvm::ffi::TensorView state, int64_t arena, int64_t value) {
    wait_value32(stream_of(state.device()), state_word(state, arena), checked_u32(value));
  }

  static void stream_write_value32(const tvm::ffi::TensorView state, int64_t arena, int64_t value) {
    write_value32(stream_of(state.device()), state_word(state, arena), checked_u32(value));
  }

  // --- batched copies ----------------------------------------------------------

  // `data` holds `count` sources, then `count` destinations, then `count` sizes.
  static void submit_memcpy_batch(const uint64_t* data, size_t count, cudaStream_t stream) {
    if (count == 0) return;
    static_assert(sizeof(uintptr_t) == sizeof(uint64_t));
    static_assert(sizeof(size_t) == sizeof(uint64_t));
    cudaMemcpyAttributes attributes{};
    attributes.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    attributes.flags = cudaMemcpyFlagPreferOverlapWithCompute;
    size_t first_attribute_index = 0;
    auto* mutable_data = const_cast<uint64_t*>(data);
#if CUDART_VERSION >= 13000
    const cudaError_t error = cudaMemcpyBatchAsync(
        reinterpret_cast<void**>(mutable_data + count),
        reinterpret_cast<void**>(mutable_data),
        reinterpret_cast<size_t*>(mutable_data + 2 * count),
        count,
        &attributes,
        &first_attribute_index,
        1,
        stream);
#else
    size_t fail_index = std::numeric_limits<size_t>::max();
    const cudaError_t error = cudaMemcpyBatchAsync(
        reinterpret_cast<void**>(mutable_data + count),
        reinterpret_cast<void**>(mutable_data),
        reinterpret_cast<size_t*>(mutable_data + 2 * count),
        count,
        &attributes,
        &first_attribute_index,
        1,
        &fail_index,
        stream);
#endif
    host::RuntimeCheck(error == cudaSuccess, "cudaMemcpyBatchAsync failed: ", cudaGetErrorString(error));
  }

  static void check_host_words(const tvm::ffi::TensorView tensor, const char* name) {
    host::RuntimeCheck(
        tensor.device().device_type == kDLCPU || tensor.device().device_type == kDLCUDAHost,
        "SCALA ",
        name,
        " must be a CPU tensor");
    host::RuntimeCheck(tensor.ndim() >= 1, "SCALA ", name, " must have at least one dimension");
  }

  // Byte copies validated against their endpoint tensors.
  //   descriptors  CPU uint64 [3, N]: source pointers, destination pointers, byte sizes
  //   endpoints    CPU int64  [4, N]: source base, source bytes, destination base, destination bytes
  //   device_id    CUDA device owning the device-side endpoints
  //   stream_handle  cudaStream_t of the submitting stream on that device
  static void memcpy_batch(
      const tvm::ffi::TensorView descriptors,
      const tvm::ffi::TensorView endpoints,
      int64_t device_id,
      int64_t stream_handle) {
    TensorMatcher({3, -1}).with_dtype<uint64_t>().with_device<kDLCPU, kDLGPUHost>().verify(descriptors);
    TensorMatcher({4, -1}).with_dtype<int64_t>().with_device<kDLCPU, kDLGPUHost>().verify(endpoints);
    const size_t count = static_cast<size_t>(descriptors.size(1));
    host::RuntimeCheck(
        count > 0 && static_cast<size_t>(endpoints.size(1)) == count,
        "SCALA byte batch endpoint counts must equal the descriptor count and be nonzero");
    const uint64_t* data = static_cast<const uint64_t*>(descriptors.data_ptr());
    const int64_t* ends = static_cast<const int64_t*>(endpoints.data_ptr());
    // Each batch has one direction across host/device memory. Reads can
    // share a zero row or COW donor. Only writes must be disjoint.
    std::vector<std::pair<uint64_t, uint64_t>> writes;
    writes.reserve(count);
    for (size_t index = 0; index < count; ++index) {
      const uint64_t source = data[index];
      const uint64_t destination = data[count + index];
      const uint64_t bytes = data[2 * count + index];
      const uint64_t source_base = static_cast<uint64_t>(ends[index]);
      const uint64_t source_bytes = static_cast<uint64_t>(ends[count + index]);
      const uint64_t destination_base = static_cast<uint64_t>(ends[2 * count + index]);
      const uint64_t destination_bytes = static_cast<uint64_t>(ends[3 * count + index]);
      host::RuntimeCheck(bytes > 0, "SCALA byte-copy size must be positive");
      host::RuntimeCheck(
          source >= source_base && source - source_base <= source_bytes &&
              bytes <= source_bytes - (source - source_base),
          "SCALA byte-copy source descriptor ",
          index,
          " is out of bounds");
      host::RuntimeCheck(
          destination >= destination_base && destination - destination_base <= destination_bytes &&
              bytes <= destination_bytes - (destination - destination_base),
          "SCALA byte-copy destination descriptor ",
          index,
          " is out of bounds");
      writes.emplace_back(destination, bytes);
    }
    if (!std::is_sorted(writes.begin(), writes.end())) {
      std::sort(writes.begin(), writes.end());
    }
    for (size_t i = 1; i < count; ++i) {
      host::RuntimeCheck(
          writes[i].first - writes[i - 1].first >= writes[i - 1].second,
          "SCALA byte-copy destination intervals overlap");
    }
    host::RuntimeCheck(device_id >= 0, "SCALA byte batch needs a CUDA device id");
    // Both tensor arguments live on the host, so the FFI call carries no device stream.
    const cudaStream_t stream = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream_handle));
    host::RuntimeCheck(stream != nullptr, "SCALA byte batch requires a non-default CUDA stream");
    submit_memcpy_batch(data, count, stream);
  }

  static void check_offsets(const tvm::ffi::TensorView offsets, int64_t jobs, int64_t descriptors, const char* name) {
    TensorMatcher({jobs + 1}).with_dtype<int64_t>().with_device<kDLCPU, kDLGPUHost>().verify(offsets);
    const int64_t* values = static_cast<const int64_t*>(offsets.data_ptr());
    host::RuntimeCheck(values[0] == 0, "SCALA ", name, " offsets must start at zero");
    for (int64_t index = 0; index < jobs; ++index) {
      host::RuntimeCheck(values[index] <= values[index + 1], "SCALA ", name, " offsets must be monotonic");
    }
    host::RuntimeCheck(values[jobs] == descriptors, "SCALA ", name, " offsets must cover every descriptor");
  }

  // One decode unit's transfer program: per job j (one layer in consumer
  // order) on the stream of its state slot: H2D(j), write READY then wait
  // CONSUMED on the slot word, D2H(j). Descriptors are flat uint64 blocks of
  // [sources, destinations, sizes] per job; offsets index descriptors.
  //   streams  CPU int64 [S]: cudaStream_t handles, one per state slot
  static void enqueue_transfer_program(
      const tvm::ffi::TensorView state,
      const tvm::ffi::TensorView h2d_descriptors,
      const tvm::ffi::TensorView h2d_offsets,
      const tvm::ffi::TensorView d2h_descriptors,
      const tvm::ffi::TensorView d2h_offsets,
      const tvm::ffi::TensorView state_slots,
      const tvm::ffi::TensorView streams) {
    uint32_t* states = state_word(state, 0);
    TensorMatcher({-1}).with_dtype<int64_t>().with_device<kDLCPU, kDLGPUHost>().verify(state_slots);
    const int64_t job_count = state_slots.numel();
    host::RuntimeCheck(job_count > 0, "SCALA transfer program requires a positive job count");
    TensorMatcher({-1}).with_dtype<uint64_t>().with_device<kDLCPU, kDLGPUHost>().verify(h2d_descriptors);
    TensorMatcher({-1}).with_dtype<uint64_t>().with_device<kDLCPU, kDLGPUHost>().verify(d2h_descriptors);
    host::RuntimeCheck(
        h2d_descriptors.numel() % 3 == 0 && d2h_descriptors.numel() % 3 == 0,
        "SCALA descriptors must contain flat [sources, destinations, sizes] jobs");
    const int64_t h2d_count = h2d_descriptors.numel() / 3;
    const int64_t d2h_count = d2h_descriptors.numel() / 3;
    check_offsets(h2d_offsets, job_count, h2d_count, "H2D");
    check_offsets(d2h_offsets, job_count, d2h_count, "D2H");
    TensorMatcher({state.numel()}).with_dtype<int64_t>().with_device<kDLCPU, kDLGPUHost>().verify(streams);
    const int64_t* stream_handles = static_cast<const int64_t*>(streams.data_ptr());
    for (int64_t slot = 0; slot < state.numel(); ++slot) {
      host::RuntimeCheck(stream_handles[slot] != 0, "SCALA transfer program requires non-default transfer streams");
    }
    const uint64_t* h2d = static_cast<const uint64_t*>(h2d_descriptors.data_ptr());
    const uint64_t* d2h = static_cast<const uint64_t*>(d2h_descriptors.data_ptr());
    const int64_t* h2d_job_offsets = static_cast<const int64_t*>(h2d_offsets.data_ptr());
    const int64_t* d2h_job_offsets = static_cast<const int64_t*>(d2h_offsets.data_ptr());
    const int64_t* slots = static_cast<const int64_t*>(state_slots.data_ptr());
    for (int64_t job = 0; job < job_count; ++job) {
      const int64_t slot = slots[job];
      host::RuntimeCheck(slot >= 0 && slot < state.numel(), "SCALA transfer program slot ", slot, " is out of bounds");
      const cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handles[slot]);
      const int64_t h2d_begin = h2d_job_offsets[job];
      const int64_t h2d_jobs = h2d_job_offsets[job + 1] - h2d_begin;
      submit_memcpy_batch(h2d_jobs == 0 ? nullptr : h2d + 3 * h2d_begin, static_cast<size_t>(h2d_jobs), stream);
      // Recycled 0/1 stays unambiguous: each slot has one FIFO producer and the
      // graph replays run on one serialized compute stream.
      write_then_wait_value32(stream, states + slot, kReady, kConsumed);
      const int64_t d2h_begin = d2h_job_offsets[job];
      const int64_t d2h_jobs = d2h_job_offsets[job + 1] - d2h_begin;
      submit_memcpy_batch(d2h_jobs == 0 ? nullptr : d2h + 3 * d2h_begin, static_cast<size_t>(d2h_jobs), stream);
    }
  }
};

}  // namespace sglang
