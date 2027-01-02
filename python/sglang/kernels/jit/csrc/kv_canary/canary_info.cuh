#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include "canary_bindings.cuh"
#include "canary_common.cuh"
#include <cstdint>

namespace sglang {

namespace canary {

constexpr uint32_t kCanaryInfoBlockSize = 128;

struct CanaryInfoKernelParams {
  LabelRows labels;
  const int64_t* out_cache_loc;
  const int32_t* next_token_ids;
  const int32_t* accept_lens;
  const float* temperatures;
  const float* top_ps;
  const int32_t* top_ks;
  const float* min_ps;
  int64_t* canary_info_out;
  int64_t num_rows;
  int64_t num_draft_tokens;
  int64_t num_label_rows;
};

SGL_DEVICE uint64_t canary_info_sampling_digest(const CanaryInfoKernelParams& p, int64_t row) {
  uint64_t h = splitmix64(kCanaryChainAnchor ^ kCanaryInfoSamplingDigestSalt);
  h = splitmix64(h ^ static_cast<uint64_t>(__float_as_uint(p.temperatures[row])));
  h = splitmix64(h ^ static_cast<uint64_t>(__float_as_uint(p.top_ps[row])));
  h = splitmix64(h ^ static_cast<uint64_t>(static_cast<int64_t>(p.top_ks[row])));
  h = splitmix64(h ^ static_cast<uint64_t>(__float_as_uint(p.min_ps[row])));
  return h;
}

__global__ void canary_info_kernel(const CanaryInfoKernelParams __grid_constant__ p) {
  const int64_t flat = static_cast<int64_t>(blockIdx.x) * kCanaryInfoBlockSize + threadIdx.x;
  if (flat >= p.num_rows * p.num_draft_tokens) {
    return;
  }
  const int64_t row = flat / p.num_draft_tokens;
  const int64_t col = flat % p.num_draft_tokens;
  if (p.accept_lens != nullptr && col >= p.accept_lens[row]) {
    p.canary_info_out[flat] = 0;
    return;
  }
  // A label row, as the plan resolved it; one outside [1, num_label_rows) is
  // unbound (UNBOUND_ROW, padding, or past the labels) and has no label to read.
  const int64_t slot = p.out_cache_loc[flat];
  if (slot < 1 || slot >= p.num_label_rows) {
    p.canary_info_out[flat] = 0;
    return;
  }
  const uint64_t prefix = compute_slot_hash(p.labels, slot);
  const uint64_t sampling = canary_info_sampling_digest(p, row);
  const uint64_t token = static_cast<uint64_t>(p.next_token_ids[flat]);
  p.canary_info_out[flat] = static_cast<int64_t>(splitmix64_mix3(prefix, token, sampling));
}

inline void canary_info_cuda(
    tvm::ffi::TensorView canary_buf,
    tvm::ffi::TensorView out_cache_loc,
    tvm::ffi::TensorView next_token_ids,
    tvm::ffi::Optional<tvm::ffi::TensorView> accept_lens,
    tvm::ffi::TensorView temperatures,
    tvm::ffi::TensorView top_ps,
    tvm::ffi::TensorView top_ks,
    tvm::ffi::TensorView min_ps,
    tvm::ffi::TensorView canary_info_out) {
  using namespace host;

  SymbolicSize N_rows = {"num_rows"};
  SymbolicSize N_draft_tokens = {"num_draft_tokens"};
  SymbolicDevice device_;
  device_.set_options<kDLGPU>();

  const LabelRows labels = match_label_rows(canary_buf, device_);
  TensorMatcher({N_rows, N_draft_tokens})  //
      .with_dtype<int64_t>()
      .with_device<kDLGPU>(device_)
      .verify(out_cache_loc)
      .verify(canary_info_out);
  TensorMatcher({N_rows, N_draft_tokens})  //
      .with_dtype<int32_t>()
      .with_device<kDLGPU>(device_)
      .verify(next_token_ids);
  if (accept_lens.has_value()) {
    TensorMatcher({N_rows})  //
        .with_dtype<int32_t>()
        .with_device<kDLGPU>(device_)
        .verify(accept_lens.value());
  }
  TensorMatcher({N_rows})  //
      .with_dtype<float>()
      .with_device<kDLGPU>(device_)
      .verify(temperatures)
      .verify(top_ps)
      .verify(min_ps);
  TensorMatcher({N_rows})  //
      .with_dtype<int32_t>()
      .with_device<kDLGPU>(device_)
      .verify(top_ks);

  const int64_t num_rows = N_rows.unwrap();
  const int64_t num_draft_tokens = N_draft_tokens.unwrap();
  const DLDevice device = device_.unwrap();

  const int64_t total = num_rows * num_draft_tokens;
  if (total == 0) {
    return;
  }

  CanaryInfoKernelParams p{};
  p.labels = labels;
  p.out_cache_loc = static_cast<const int64_t*>(out_cache_loc.data_ptr());
  p.next_token_ids = static_cast<const int32_t*>(next_token_ids.data_ptr());
  p.accept_lens = accept_lens.has_value() ? static_cast<const int32_t*>(accept_lens.value().data_ptr()) : nullptr;
  p.temperatures = static_cast<const float*>(temperatures.data_ptr());
  p.top_ps = static_cast<const float*>(top_ps.data_ptr());
  p.top_ks = static_cast<const int32_t*>(top_ks.data_ptr());
  p.min_ps = static_cast<const float*>(min_ps.data_ptr());
  p.canary_info_out = static_cast<int64_t*>(canary_info_out.data_ptr());
  p.num_rows = num_rows;
  p.num_draft_tokens = num_draft_tokens;
  p.num_label_rows = canary_buf.size(0) * canary_buf.size(1);

  const uint32_t grid = static_cast<uint32_t>((total + kCanaryInfoBlockSize - 1) / kCanaryInfoBlockSize);
  LaunchKernel(grid, kCanaryInfoBlockSize, device)(canary_info_kernel, p);
}

}  // namespace canary

}  // namespace sglang
