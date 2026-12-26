// LP count kernel: per-logical-expert token counts from router output in one
// launch, replacing the 8-op torch chain in LPLBSolver.solve() step 1
// (int64 cast, arange, compare, masked_fill, where, zeros, ones_like,
// scatter_add).
//
// Semantics match `_count_local_logical_experts` exactly: rows past
// `num_token_non_padded` are dropped (they may hold stale in-range ids), and
// negative ids are dropped (the -1 padding sentinel). Dropped slots count
// into the tail slot of the `(NUM_LOGICAL + 1)`-entry buffer, which the
// caller slices off -- atomicAdd is order-independent for integers, so the
// result is deterministic run to run.
//
// `num_token_non_padded` is read on the device (one broadcast load), so the
// kernel is CUDA-graph capturable: the bound's value can change between
// replays while its address stays static.
//
// The output is int32 end to end: the EP all-reduce runs on int32 (NCCL
// native) and `lp_prep` reads int32, converting in-register. This keeps the
// count path free of the `.float()` cast kernel and of float atomics (whose
// order would vary run to run).

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

template <int NUM_LOGICAL, int BLOCK_DIM>
__global__ void lp_count_kernel(
    int32_t* __restrict__ counts,                  // (NUM_LOGICAL + 1,) -- tail slot absorbs dropped ids
    const int32_t* __restrict__ flat_ids,          // (N,) -- flattened topk_ids, row-major
    const int32_t* __restrict__ num_token_non_padded,  // nullptr or scalar -- rows < bound are real
    int n,
    int topk_width) {
  const int idx = blockIdx.x * BLOCK_DIM + threadIdx.x;
  if (idx >= n) return;

  int id = flat_ids[idx];
  if (num_token_non_padded != nullptr) {
    const int row = idx / topk_width;
    if (row >= __ldg(num_token_non_padded)) id = -1;
  }
  const int slot = (id >= 0 && id < NUM_LOGICAL) ? id : NUM_LOGICAL;
  atomicAdd(counts + slot, 1);
}

template <int NUM_LOGICAL, int BLOCK_DIM>
void lp_count(
    tvm::ffi::TensorView counts,
    tvm::ffi::TensorView flat_ids,
    const tvm::ffi::Optional<tvm::ffi::TensorView>& num_token_non_padded,
    int64_t topk_width) {
  using namespace host;

  auto N = SymbolicSize{"num_ids"};
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLGPU>();
  TensorMatcher({NUM_LOGICAL + 1}).with_dtype<int32_t>().with_device(device_).verify(counts);
  TensorMatcher({N}).with_dtype<int32_t>().with_device(device_).verify(flat_ids);
  const int32_t* bound_ptr = nullptr;
  if (num_token_non_padded.has_value()) {
    tvm::ffi::TensorView bound = num_token_non_padded.value();
    // 0-dim int32 scalar at runtime (forward_batch_info builds it via
    // torch.tensor(...).to(device) / .squeeze(0)); accept any single-element
    // int32 CUDA tensor, like hash_topk's MaskKernel does.
    RuntimeCheck(
        bound.numel() == 1 && is_type<int32_t>(bound.dtype())
            && bound.device().device_type == kDLGPU,
        "lp_count: num_token_non_padded must be a CUDA int32 scalar");
    bound_ptr = static_cast<const int32_t*>(bound.data_ptr());
  }
  CHECK_HOST(topk_width >= 1) << "lp_count: topk_width must be positive";

  const int n = static_cast<int>(N.unwrap());
  if (n == 0) return;
  constexpr auto kernel = lp_count_kernel<NUM_LOGICAL, BLOCK_DIM>;
  const auto device = device_.unwrap();
  LaunchKernel(/*grid=*/(n + BLOCK_DIM - 1) / BLOCK_DIM, /*block=*/BLOCK_DIM, device, 0)(
      kernel,
      static_cast<int32_t*>(counts.data_ptr()),
      static_cast<const int32_t*>(flat_ids.data_ptr()),
      bound_ptr,
      n,
      static_cast<int>(topk_width));
}

}  // namespace sglang
