#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <algorithm>
#include <cstdint>
#include <limits>

#if SGL_ARCH_BLACKWELL_OR_GREATER
#include <cooperative_groups.h>
#endif

namespace sglang {
namespace cutlass_moe {

template <bool kTransposeProblemSizes>
__global__ void count_expert_routes(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ problem_sizes1,
    int32_t* __restrict__ problem_sizes2,
    int32_t num_routes,
    int32_t n,
    int32_t k) {
  __shared__ int32_t count;
  if (threadIdx.x == 0) count = 0;
  __syncthreads();

  const int32_t expert = blockIdx.x;
  int32_t local_count = 0;
  for (uint32_t i = threadIdx.x; i < static_cast<uint32_t>(num_routes); i += blockDim.x) {
    local_count += topk_ids[i] == expert;
  }
  atomicAdd(&count, local_count);
  __syncthreads();

  if (threadIdx.x == 0) {
    constexpr int kCountColumn = kTransposeProblemSizes ? 1 : 0;
    constexpr int kOutputColumn = 1 - kCountColumn;
    problem_sizes1[expert * 3 + kCountColumn] = count;
    problem_sizes1[expert * 3 + kOutputColumn] = 2 * n;
    problem_sizes1[expert * 3 + 2] = k;
    problem_sizes2[expert * 3 + kCountColumn] = count;
    problem_sizes2[expert * 3 + kOutputColumn] = k;
    problem_sizes2[expert * 3 + 2] = n;
  }
}

template <bool kTransposeProblemSizes>
__global__ void compute_expert_offsets(
    const int32_t* __restrict__ problem_sizes1,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ blockscale_offsets,
    int32_t num_experts) {
  int32_t offset = 0;
  int32_t blockscale_offset = 0;
  expert_offsets[0] = 0;
  if (blockscale_offsets != nullptr) blockscale_offsets[0] = 0;
  for (int32_t expert = 0; expert < num_experts; ++expert) {
    constexpr int kCountColumn = kTransposeProblemSizes ? 1 : 0;
    const int32_t count = problem_sizes1[expert * 3 + kCountColumn];
    offset += count;
    expert_offsets[expert + 1] = offset;
    if (blockscale_offsets != nullptr) {
      blockscale_offset += (count + 127) / 128 * 128;
      blockscale_offsets[expert + 1] = blockscale_offset;
    }
  }
}

__global__ void complete_route_maps(
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ input_permutation,
    int32_t* __restrict__ output_permutation,
    int32_t num_routes,
    int32_t topk,
    int32_t num_experts) {
  const int32_t expert = blockIdx.x;
  // Exactly one CTA owns each expert's interval, so its cursor is block-local.
  __shared__ int32_t cursor;
  if (threadIdx.x == 0) cursor = expert_offsets[expert];
  __syncthreads();
  for (uint32_t i = threadIdx.x; i < static_cast<uint32_t>(num_routes); i += blockDim.x) {
    const int32_t route = topk_ids[i];
    if (route == expert) {
      const int32_t destination = atomicAdd(&cursor, 1);
      input_permutation[destination] = i / topk;
      output_permutation[i] = destination;
    } else if (expert == 0 && (route < 0 || route >= num_experts)) {
      output_permutation[i] = -1;
    }
  }

  // The grouped GEMMs use only [0, live); full-capacity gathers also read the tail.
  const int32_t live = expert_offsets[num_experts];
  const int64_t thread = static_cast<int64_t>(expert) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(num_experts) * blockDim.x;
  for (int64_t i = live + thread; i < num_routes; i += stride) {
    input_permutation[i] = 0;
  }
}

#if SGL_ARCH_BLACKWELL_OR_GREATER
// Parallel two-level warp scan over up to kMaxExperts (<= 512) experts.
// Writes expert_offsets, optional blockscale_offsets, problem_sizes1/2,
// and returns the exclusive offset for expert `tid` (valid when tid < num_experts)
// plus the total live count in `out_live` (valid on all threads).
template <bool kTransposeProblemSizes, int kMaxExperts>
SGL_DEVICE int32_t parallel_prefix_sum_experts(
    int32_t total_cnt,
    int32_t* __restrict__ s_warp_sums,
    int32_t* __restrict__ s_bs_warp_sums,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ blockscale_offsets,
    int32_t* __restrict__ problem_sizes1,
    int32_t* __restrict__ problem_sizes2,
    int32_t num_experts,
    int32_t n,
    int32_t k,
    int32_t& out_live) {
  static_assert(kMaxExperts <= 512 && kMaxExperts % 32 == 0);
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int num_warps_e = (num_experts + 31) >> 5;

  const int32_t cnt = (tid < num_experts) ? total_cnt : 0;
  const int32_t bs_cnt = (tid < num_experts) ? ((cnt + 127) / 128 * 128) : 0;

  const int32_t scan = device::warp::inclusive_sum(cnt, lane_id);
  const int32_t bs_scan = device::warp::inclusive_sum(bs_cnt, lane_id);
  if (lane_id == 31 && warp_id < (kMaxExperts / 32)) {
    s_warp_sums[warp_id] = scan;
    s_bs_warp_sums[warp_id] = bs_scan;
  }
  __syncthreads();

  if (warp_id == 0) {
    int32_t wv = (lane_id < num_warps_e) ? s_warp_sums[lane_id] : 0;
    int32_t bsv = (lane_id < num_warps_e) ? s_bs_warp_sums[lane_id] : 0;
    wv = device::warp::inclusive_sum(wv, lane_id);
    bsv = device::warp::inclusive_sum(bsv, lane_id);
    if (lane_id < num_warps_e) {
      s_warp_sums[lane_id] = wv;
      s_bs_warp_sums[lane_id] = bsv;
    }
  }
  __syncthreads();

  out_live = s_warp_sums[num_warps_e - 1];
  const int32_t warp_base = (warp_id > 0 && warp_id < num_warps_e) ? s_warp_sums[warp_id - 1] : 0;
  const int32_t bs_warp_base = (warp_id > 0 && warp_id < num_warps_e) ? s_bs_warp_sums[warp_id - 1] : 0;

  int32_t exc = 0;
  if (tid < num_experts) {
    exc = warp_base + scan - cnt;
    expert_offsets[tid] = exc;
    if (blockscale_offsets != nullptr) {
      blockscale_offsets[tid] = bs_warp_base + bs_scan - bs_cnt;
    }
    constexpr int kCountColumn = kTransposeProblemSizes ? 1 : 0;
    constexpr int kOutputColumn = 1 - kCountColumn;
    problem_sizes1[tid * 3 + kCountColumn] = cnt;
    problem_sizes1[tid * 3 + kOutputColumn] = 2 * n;
    problem_sizes1[tid * 3 + 2] = k;
    problem_sizes2[tid * 3 + kCountColumn] = cnt;
    problem_sizes2[tid * 3 + kOutputColumn] = k;
    problem_sizes2[tid * 3 + 2] = n;
  }
  if (tid == 0) {
    expert_offsets[num_experts] = out_live;
    if (blockscale_offsets != nullptr) {
      blockscale_offsets[num_experts] = s_bs_warp_sums[num_warps_e - 1];
    }
  }
  return exc;
}

// Single-CTA fused O(num_routes + num_experts) kernel for small/decode batches.
// Replaces 3 separate O(E * R) launches with 1 launch and zero global scratch.
template <bool kTransposeProblemSizes, int kThreads, int kMaxExperts>
__global__ void __launch_bounds__(kThreads) prepare_moe_fused_single_cta(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ blockscale_offsets,
    int32_t* __restrict__ problem_sizes1,
    int32_t* __restrict__ problem_sizes2,
    int32_t* __restrict__ input_permutation,
    int32_t* __restrict__ output_permutation,
    int32_t num_routes,
    device::math::fast_mod_div_u32_t topk_div,
    int32_t num_experts,
    int32_t n,
    int32_t k) {
  __shared__ int32_t s_counts[kMaxExperts];
  __shared__ int32_t s_cursors[kMaxExperts];
  __shared__ int32_t s_warp_sums[kMaxExperts / 32];
  __shared__ int32_t s_bs_warp_sums[kMaxExperts / 32];

  const int tid = threadIdx.x;
  for (int e = tid; e < num_experts; e += kThreads) {
    s_counts[e] = 0;
  }
  __syncthreads();

  for (uint32_t i = static_cast<uint32_t>(tid); i < static_cast<uint32_t>(num_routes); i += kThreads) {
    const int32_t e = __ldg(topk_ids + i);
    if (e >= 0 && e < num_experts) {
      atomicAdd(&s_counts[e], 1);
    }
  }
  __syncthreads();

  int32_t live = 0;
  const int32_t total_cnt = (tid < num_experts) ? s_counts[tid] : 0;
  const int32_t exc = parallel_prefix_sum_experts<kTransposeProblemSizes, kMaxExperts>(
      total_cnt,
      s_warp_sums,
      s_bs_warp_sums,
      expert_offsets,
      blockscale_offsets,
      problem_sizes1,
      problem_sizes2,
      num_experts,
      n,
      k,
      live);
  if (tid < num_experts) {
    s_cursors[tid] = exc;
  }
  __syncthreads();

  for (uint32_t i = static_cast<uint32_t>(tid); i < static_cast<uint32_t>(num_routes); i += kThreads) {
    const int32_t e = __ldg(topk_ids + i);
    if (e >= 0 && e < num_experts) {
      const int32_t dst = atomicAdd(&s_cursors[e], 1);
      input_permutation[dst] = static_cast<int32_t>(i / topk_div);
      output_permutation[i] = dst;
    } else {
      output_permutation[i] = -1;
    }
  }

  for (int64_t i = static_cast<int64_t>(live) + tid; i < num_routes; i += kThreads) {
    input_permutation[i] = 0;
  }
}

// Multi-CTA Blackwell Cluster + Distributed Shared Memory (DSMEM) fused kernel.
// Each CTA histograms and scatters a disjoint slice of topk_ids using private
// shared-memory cursors distributed via cluster.map_shared_rank -- 1 launch,
// O(num_routes / kClusterSize) work per CTA, zero global scratch memory.
template <bool kTransposeProblemSizes, int kThreads, int kMaxExperts, int kClusterSize>
__global__ void __cluster_dims__(kClusterSize, 1, 1) __launch_bounds__(kThreads) prepare_moe_fused_cluster(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ blockscale_offsets,
    int32_t* __restrict__ problem_sizes1,
    int32_t* __restrict__ problem_sizes2,
    int32_t* __restrict__ input_permutation,
    int32_t* __restrict__ output_permutation,
    int32_t num_routes,
    device::math::fast_mod_div_u32_t topk_div,
    int32_t num_experts,
    int32_t n,
    int32_t k) {
  __shared__ int32_t s_counts[kMaxExperts];
  __shared__ int32_t s_cursors[kMaxExperts];
  __shared__ int32_t s_warp_sums[kMaxExperts / 32];
  __shared__ int32_t s_bs_warp_sums[kMaxExperts / 32];
  __shared__ int32_t s_live;

  auto cluster = cooperative_groups::this_cluster();
  const int rank = static_cast<int>(cluster.block_rank());
  const int tid = threadIdx.x;

  for (int e = tid; e < num_experts; e += kThreads) {
    s_counts[e] = 0;
  }
  __syncthreads();

  const uint32_t start = static_cast<uint32_t>((static_cast<uint64_t>(num_routes) * rank) / kClusterSize);
  const uint32_t end = static_cast<uint32_t>((static_cast<uint64_t>(num_routes) * (rank + 1)) / kClusterSize);
  for (uint32_t i = start + static_cast<uint32_t>(tid); i < end; i += kThreads) {
    const int32_t e = __ldg(topk_ids + i);
    if (e >= 0 && e < num_experts) {
      atomicAdd(&s_counts[e], 1);
    }
  }
  cluster.sync();

  if (rank == 0) {
    int32_t local_c[kClusterSize];
    int32_t total_cnt = 0;
    if (tid < num_experts) {
#pragma unroll
      for (int c = 0; c < kClusterSize; ++c) {
        const int32_t* remote_counts = cluster.map_shared_rank(s_counts, c);
        local_c[c] = remote_counts[tid];
        total_cnt += local_c[c];
      }
    }

    int32_t live = 0;
    int32_t cur = parallel_prefix_sum_experts<kTransposeProblemSizes, kMaxExperts>(
        total_cnt,
        s_warp_sums,
        s_bs_warp_sums,
        expert_offsets,
        blockscale_offsets,
        problem_sizes1,
        problem_sizes2,
        num_experts,
        n,
        k,
        live);

    if (tid < num_experts) {
#pragma unroll
      for (int c = 0; c < kClusterSize; ++c) {
        int32_t* remote_cursors = cluster.map_shared_rank(s_cursors, c);
        remote_cursors[tid] = cur;
        cur += local_c[c];
      }
    }
    if (tid == 0) {
#pragma unroll
      for (int c = 0; c < kClusterSize; ++c) {
        *cluster.map_shared_rank(&s_live, c) = live;
      }
    }
  }
  cluster.sync();

  for (uint32_t i = start + static_cast<uint32_t>(tid); i < end; i += kThreads) {
    const int32_t e = __ldg(topk_ids + i);
    if (e >= 0 && e < num_experts) {
      const int32_t dst = atomicAdd(&s_cursors[e], 1);
      input_permutation[dst] = static_cast<int32_t>(i / topk_div);
      output_permutation[i] = dst;
    } else {
      output_permutation[i] = -1;
    }
  }

  const int64_t live = s_live;
  const int64_t gtid = static_cast<int64_t>(rank) * kThreads + tid;
  const int64_t gstride = static_cast<int64_t>(kClusterSize) * kThreads;
  for (int64_t i = live + gtid; i < num_routes; i += gstride) {
    input_permutation[i] = 0;
  }
}
#endif

}  // namespace cutlass_moe

/// \brief Prepare CUTLASS grouped-GEMM shapes and complete route maps.
/// \param input_permutation Destination-to-token map, with zero-filled unused capacity.
/// \param output_permutation Route-to-destination map, with -1 for ids outside [0, num_experts).
/// \param blockscale_offsets Optional MXFP8 row offsets, rounded up to 128 per expert.
template <bool kTransposeProblemSizes = false>
inline void cutlass_prepare_moe_input(
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView expert_offsets,
    tvm::ffi::TensorView problem_sizes1,
    tvm::ffi::TensorView problem_sizes2,
    tvm::ffi::TensorView input_permutation,
    tvm::ffi::TensorView output_permutation,
    int64_t num_experts,
    int64_t n,
    int64_t k,
    tvm::ffi::Optional<tvm::ffi::TensorView> blockscale_offsets) {
  using namespace host;
  constexpr int64_t max_index = std::numeric_limits<int32_t>::max();
  CHECK_HOST(num_experts > 0 && num_experts <= max_index / 3);
  CHECK_HOST(n > 0 && n <= max_index / 2 && k > 0 && k <= max_index);

  auto device = SymbolicDevice{};
  auto tokens = SymbolicSize{"tokens"};
  auto topk = SymbolicSize{"topk"};
  TensorMatcher({tokens, topk})
      .with_strides({-1, -1})
      .with_dtype<int32_t>()
      .with_device<kDLGPU>(device)
      .verify(topk_ids);
  const int64_t num_routes = topk_ids.numel();
  // Empty PyTorch dimensions can have noncanonical strides; no ID is read.
  RuntimeCheck(num_routes == 0 || topk_ids.is_contiguous(), "topk_ids must be contiguous when nonempty");
  CHECK_HOST(num_routes <= max_index);
  TensorMatcher({num_experts + 1}).with_dtype<int32_t>().with_device(device).verify(expert_offsets);
  TensorMatcher({num_experts, 3})
      .with_dtype<int32_t>()
      .with_device(device)
      .verify(problem_sizes1)
      .verify(problem_sizes2);
  TensorMatcher({num_routes})
      .with_dtype<int32_t>()
      .with_device(device)
      .verify(input_permutation)
      .verify(output_permutation);

  int32_t* blockscale_ptr = nullptr;
  if (blockscale_offsets.has_value()) {
    TensorMatcher({num_experts + 1}).with_dtype<int32_t>().with_device(device).verify(blockscale_offsets.value());
    CHECK_HOST(num_routes + 127 * std::min(num_experts, num_routes) <= max_index);
    blockscale_ptr = static_cast<int32_t*>(blockscale_offsets.value().data_ptr());
  }

  const auto threads = static_cast<uint32_t>(std::min<int64_t>(512, std::max<int64_t>(1, num_routes)));
  const auto experts = static_cast<uint32_t>(num_experts);
  const auto routes = static_cast<int32_t>(num_routes);
  const auto* ids = static_cast<const int32_t*>(topk_ids.data_ptr());
  auto* sizes1 = static_cast<int32_t*>(problem_sizes1.data_ptr());
  auto* sizes2 = static_cast<int32_t*>(problem_sizes2.data_ptr());
  auto* offsets = static_cast<int32_t*>(expert_offsets.data_ptr());
  const auto stream = LaunchKernel::resolve_device(device.unwrap());

#if SGL_ARCH_BLACKWELL_OR_GREATER
  if (num_experts <= 512) {
    constexpr int kFusedThreads = 512;
    constexpr int kMaxExperts = 512;
    const uint32_t topk_u32 = topk.unwrap() > 0 ? static_cast<uint32_t>(topk.unwrap()) : 1u;
    const auto topk_div = device::math::fast_mod_div_u32_t(topk_u32);
    auto* in_perm = static_cast<int32_t*>(input_permutation.data_ptr());
    auto* out_perm = static_cast<int32_t*>(output_permutation.data_ptr());
    if (routes <= 1024) {
      LaunchKernel(dim3(1u), dim3(kFusedThreads), stream)(
          cutlass_moe::prepare_moe_fused_single_cta<kTransposeProblemSizes, kFusedThreads, kMaxExperts>,
          ids,
          offsets,
          blockscale_ptr,
          sizes1,
          sizes2,
          in_perm,
          out_perm,
          routes,
          topk_div,
          static_cast<int32_t>(num_experts),
          static_cast<int32_t>(n),
          static_cast<int32_t>(k));
    } else if (routes <= 2048) {
      LaunchKernel(dim3(4u), dim3(kFusedThreads), stream)(
          cutlass_moe::prepare_moe_fused_cluster<kTransposeProblemSizes, kFusedThreads, kMaxExperts, 4>,
          ids,
          offsets,
          blockscale_ptr,
          sizes1,
          sizes2,
          in_perm,
          out_perm,
          routes,
          topk_div,
          static_cast<int32_t>(num_experts),
          static_cast<int32_t>(n),
          static_cast<int32_t>(k));
    } else {
      LaunchKernel(dim3(8u), dim3(kFusedThreads), stream)(
          cutlass_moe::prepare_moe_fused_cluster<kTransposeProblemSizes, kFusedThreads, kMaxExperts, 8>,
          ids,
          offsets,
          blockscale_ptr,
          sizes1,
          sizes2,
          in_perm,
          out_perm,
          routes,
          topk_div,
          static_cast<int32_t>(num_experts),
          static_cast<int32_t>(n),
          static_cast<int32_t>(k));
    }
    return;
  }
#endif

  LaunchKernel(dim3(experts), dim3(threads), stream)(
      cutlass_moe::count_expert_routes<kTransposeProblemSizes>,
      ids,
      sizes1,
      sizes2,
      routes,
      static_cast<int32_t>(n),
      static_cast<int32_t>(k));
  LaunchKernel(dim3(1), dim3(1), stream)(
      cutlass_moe::compute_expert_offsets<kTransposeProblemSizes>,
      sizes1,
      offsets,
      blockscale_ptr,
      static_cast<int32_t>(num_experts));
  if (num_routes != 0) {
    LaunchKernel(dim3(experts), dim3(threads), stream)(
        cutlass_moe::complete_route_maps,
        ids,
        offsets,
        static_cast<int32_t*>(input_permutation.data_ptr()),
        static_cast<int32_t*>(output_permutation.data_ptr()),
        routes,
        static_cast<int32_t>(topk.unwrap()),
        static_cast<int32_t>(num_experts));
  }
}

}  // namespace sglang
