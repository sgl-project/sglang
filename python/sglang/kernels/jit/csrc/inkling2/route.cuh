// SPDX-License-Identifier: Apache-2.0
// Stable sort of routed expert ids by expert, and the grouped GEMM metadata of
// one rank's experts, in one CTA. Equal to the Triton _route_metadata in inkling2_route.py.

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace sglang::inkling2_route {

constexpr int kThreads = 1024;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxIds = 4096;
constexpr int kRounds = kMaxIds / kThreads;

// Exclusive scan of values[0, count) in place (count <= kThreads); returns the total.
__device__ __forceinline__ int block_exclusive_scan(int* values, int count, int* warp_sums) {
  int const lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  int v = threadIdx.x < count ? values[threadIdx.x] : 0;
  int x = v;
#pragma unroll
  for (int s = 1; s < 32; s *= 2) {
    int y = __shfl_up_sync(0xFFFFFFFF, x, s);
    if (lane >= s) x += y;
  }
  if (lane == 31) warp_sums[warp] = x;
  __syncthreads();
  if (warp == 0) {
    int w = warp_sums[lane];
#pragma unroll
    for (int s = 1; s < 32; s *= 2) {
      int y = __shfl_up_sync(0xFFFFFFFF, w, s);
      if (lane >= s) w += y;
    }
    warp_sums[lane] = w;
  }
  __syncthreads();
  int total = warp_sums[kWarps - 1];
  if (threadIdx.x < count) values[threadIdx.x] = x - v + (warp ? warp_sums[warp - 1] : 0);
  __syncthreads();
  return total;
}

// Shared memory of route_metadata_kernel for n ids and E experts.
struct Layout {
  int chunks, stride;  // 32-id chunks; experts per chunk row, rounded to 8
  size_t counts, expert_start, sorted, dst2src, gammas, bounds, bytes;
  __host__ __device__ Layout(int n, int experts, int num_local) {
    chunks = (n + 31) / 32;
    stride = (experts + 7) / 8 * 8;
    auto round = [](size_t v) { return (v + 15) / 16 * 16; };
    counts = 0;
    expert_start = round(counts + size_t(chunks) * stride * 2);
    sorted = round(expert_start + (experts + 1) * 4);
    dst2src = round(sorted + n * 4);
    gammas = round(dst2src + n * 4);
    bounds = round(gammas + n * 4);
    bytes = round(bounds + (num_local + 1) * 4);
  }
};

// Lanes of the warp holding the same expert id (ids below 1024).
__device__ __forceinline__ unsigned same_lanes(int expert) {
  unsigned same = 0xFFFFFFFF;
#pragma unroll
  for (int bit = 0; bit < 10; ++bit) {
    bool const set = (expert >> bit) & 1;
    unsigned const lanes = __ballot_sync(0xFFFFFFFF, set);
    same &= set ? lanes : ~lanes;
  }
  return same;
}

// Stable counting sort: each 32-id chunk ranks its ids per expert and records
// per-expert chunk counts in counts[chunk][expert]; a prefix over chunks per
// expert and a scan over experts give every id its sorted position.
__global__ void __launch_bounds__(kThreads) route_metadata_kernel(
    int const* __restrict__ ids,
    float const* __restrict__ weights,
    int* sorted_ids,
    int* src2dst,
    int* dst2src,
    float* gammas,
    int* counts,
    int* offsets,
    int* block_offsets,
    int* schedule,
    int n,
    int start,
    int num_local,
    int num_experts,
    int max_blocks,
    int block_m) {
  extern __shared__ __align__(16) unsigned char smem[];
  Layout const layout(n, num_experts, num_local);
  int const chunks = layout.chunks, stride = layout.stride;
  uint16_t* chunk_counts = reinterpret_cast<uint16_t*>(smem + layout.counts);
  int* expert_start = reinterpret_cast<int*>(smem + layout.expert_start);
  int* sorted_s = reinterpret_cast<int*>(smem + layout.sorted);
  int* dst2src_s = reinterpret_cast<int*>(smem + layout.dst2src);
  float* gammas_s = reinterpret_cast<float*>(smem + layout.gammas);
  int* bounds = reinterpret_cast<int*>(smem + layout.bounds);
  __shared__ int warp_sums[kWarps];
  int const lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  for (int i = threadIdx.x; i < chunks * stride / 8; i += kThreads)
    reinterpret_cast<uint4*>(chunk_counts)[i] = make_uint4(0, 0, 0, 0);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");
  int expert[kRounds], rank[kRounds];
  float weight[kRounds];
#pragma unroll
  for (int r = 0; r < kRounds; ++r) {
    int const p = r * kThreads + threadIdx.x;
    expert[r] = p < n ? ids[p] : 1023;
    weight[r] = p < n ? weights[p] : 0.0f;
  }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < kRounds; ++r) {
    if (r * kThreads + warp * 32 >= n) break;
    unsigned const same = same_lanes(expert[r]);
    rank[r] = __popc(same & ((1u << lane) - 1));
    if (expert[r] < num_experts && lane == __ffs(same) - 1)
      chunk_counts[(r * kWarps + warp) * stride + expert[r]] = __popc(same);
  }
  __syncthreads();
  for (int e = threadIdx.x; e < num_experts; e += kThreads) {
    int sum = 0;
#pragma unroll 8
    for (int c = 0; c < chunks; ++c) {
      int const count = chunk_counts[c * stride + e];
      chunk_counts[c * stride + e] = uint16_t(sum);
      sum += count;
    }
    expert_start[e] = sum;
  }
  __syncthreads();
  for (int base = 0, chunk = 0; chunk < num_experts; chunk += kThreads) {
    int const count = min(kThreads, num_experts - chunk);
    int const total = block_exclusive_scan(expert_start + chunk, count, warp_sums);
    if (threadIdx.x < count) expert_start[chunk + threadIdx.x] += base;
    __syncthreads();
    base += total;
    if (chunk + kThreads >= num_experts && threadIdx.x == 0) expert_start[num_experts] = base;
  }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < kRounds; ++r) {
    int const p = r * kThreads + threadIdx.x;
    if (p < n) {
      int const e = expert[r];
      int const dst = expert_start[e] + chunk_counts[p / 32 * stride + e] + rank[r];
      sorted_s[dst] = e;
      dst2src_s[dst] = p;
      gammas_s[dst] = weight[r];
      src2dst[p] = dst;
    }
  }
  for (int e = threadIdx.x; e <= num_local; e += kThreads) {
    int const offset = expert_start[min(start + e, num_experts)];
    offsets[e] = offset;
    bounds[e] = offset;
  }
  __syncthreads();
  for (int i = threadIdx.x; i < n; i += kThreads) {
    sorted_ids[i] = sorted_s[i];
    dst2src[i] = dst2src_s[i];
    gammas[i] = gammas_s[i];
  }
  int c = 0;
  if (threadIdx.x < num_local) {
    c = bounds[threadIdx.x + 1] - bounds[threadIdx.x];
    counts[threadIdx.x] = c;
  }
  __syncthreads();
  if (threadIdx.x < num_local) bounds[threadIdx.x] = (c + block_m - 1) / block_m;
  __syncthreads();
  int const total = block_exclusive_scan(bounds, num_local, warp_sums);
  if (threadIdx.x < num_local) block_offsets[threadIdx.x] = bounds[threadIdx.x];
  if (threadIdx.x == 0) {
    block_offsets[num_local] = total;
    bounds[num_local] = total;
  }
  __syncthreads();
  for (int slot = threadIdx.x; slot < max_blocks; slot += kThreads) {
    int lo = 0, hi = num_local;
    while (lo < hi) {
      int mid = (lo + hi + 1) / 2;
      if (bounds[mid] > slot)
        hi = mid - 1;
      else
        lo = mid;
    }
    schedule[slot] = slot < total ? ((slot - bounds[lo]) << 16) + lo : -1;
  }
}

void route_metadata(
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView weights,
    tvm::ffi::TensorView sorted_ids,
    tvm::ffi::TensorView src2dst,
    tvm::ffi::TensorView dst2src,
    tvm::ffi::TensorView gammas,
    tvm::ffi::TensorView counts,
    tvm::ffi::TensorView offsets,
    tvm::ffi::TensorView block_offsets,
    tvm::ffi::TensorView schedule,
    int64_t start,
    int64_t num_experts,
    int64_t block_m) {
  int n = ids.numel(), num_local = counts.numel();
  host::RuntimeCheck(n <= kMaxIds && start + num_local <= num_experts, "Unsupported route metadata shape");
  host::RuntimeCheck(num_local < kThreads && num_experts < 1023, "Unsupported route metadata shape");
  size_t const smem = Layout(n, int(num_experts), num_local).bytes;
  auto kernel = route_metadata_kernel;
  if (smem > 48 * 1024)
    host::RuntimeCheck(
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)) == cudaSuccess,
        "Cannot set route metadata shared memory");
  host::LaunchKernel(1, kThreads, ids.device(), smem)
      .enable_pdl(true)(
          kernel,
          static_cast<int const*>(ids.data_ptr()),
          static_cast<float const*>(weights.data_ptr()),
          static_cast<int*>(sorted_ids.data_ptr()),
          static_cast<int*>(src2dst.data_ptr()),
          static_cast<int*>(dst2src.data_ptr()),
          static_cast<float*>(gammas.data_ptr()),
          static_cast<int*>(counts.data_ptr()),
          static_cast<int*>(offsets.data_ptr()),
          static_cast<int*>(block_offsets.data_ptr()),
          static_cast<int*>(schedule.data_ptr()),
          n,
          int(start),
          num_local,
          int(num_experts),
          int(schedule.numel()),
          int(block_m));
}

__device__ __forceinline__ uint32_t fpval_to_key(float f) {
  uint32_t const u = __float_as_uint(f);
  return u ^ (static_cast<uint32_t>(-static_cast<int32_t>(u >> 31)) | 0x80000000u);
}

// Warp-per-row top-8 sigmoid router with logsigmoid renormalization; bitwise equal
// to Triton _route_topk in inkling2_route.py (including ties and negative NaNs).
template <int kWarpsPerBlock, int kChunks, bool kSingleGroup, bool kHasBias, bool kWriteLogits, bool kUsePdl>
__global__ void __launch_bounds__(kWarpsPerBlock * 32) route_topk8_kernel(
    float const* __restrict__ partials,
    float const* __restrict__ bias,
    float* __restrict__ logits_out,
    int* __restrict__ ids_out,
    float* __restrict__ weights_out,
    float const* __restrict__ global_scale,
    float route_scale,
    int M,
    int N,
    int G) {
  constexpr int kValsPerLane = kChunks * 4;
  int const lane = threadIdx.x & 31;
  int const warp = threadIdx.x >> 5;
  int const row = blockIdx.x * kWarpsPerBlock + warp;
  if (row >= M) return;

  float const gscale = __ldg(global_scale);
  bool const aligned4_p = (N & 3) == 0 && (reinterpret_cast<uintptr_t>(partials) & 15) == 0;
  bool const aligned4_b = (N & 3) == 0 && (reinterpret_cast<uintptr_t>(bias) & 15) == 0;
  bool const aligned4_l = (N & 3) == 0 && (reinterpret_cast<uintptr_t>(logits_out) & 15) == 0;

  sglang::device::PDLWaitPrimary<kUsePdl>();

  float raw[kValsPerLane];
  int64_t const row_off = static_cast<int64_t>(row) * N;
  int64_t const grp_stride = static_cast<int64_t>(M) * N;

#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    int const base = c * 128 + lane * 4;
    if (aligned4_p && base + 3 < N) {
      float4 const v = *reinterpret_cast<float4 const*>(partials + row_off + base);
      raw[c * 4 + 0] = v.x;
      raw[c * 4 + 1] = v.y;
      raw[c * 4 + 2] = v.z;
      raw[c * 4 + 3] = v.w;
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int const col = base + j;
        raw[c * 4 + j] = col < N ? partials[row_off + col] : 0.0f;
      }
    }
  }

  if constexpr (!kSingleGroup) {
    for (int g = 1; g < G; ++g) {
      float const* p_row = partials + g * grp_stride + row_off;
#pragma unroll
      for (int c = 0; c < kChunks; ++c) {
        int const base = c * 128 + lane * 4;
        if (aligned4_p && base + 3 < N) {
          float4 const v = *reinterpret_cast<float4 const*>(p_row + base);
          raw[c * 4 + 0] = __fadd_rn(raw[c * 4 + 0], v.x);
          raw[c * 4 + 1] = __fadd_rn(raw[c * 4 + 1], v.y);
          raw[c * 4 + 2] = __fadd_rn(raw[c * 4 + 2], v.z);
          raw[c * 4 + 3] = __fadd_rn(raw[c * 4 + 3], v.w);
        } else {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            int const col = base + j;
            if (col < N) raw[c * 4 + j] = __fadd_rn(raw[c * 4 + j], p_row[col]);
          }
        }
      }
    }
  }

  if constexpr (kWriteLogits) {
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
      int const base = c * 128 + lane * 4;
      if (aligned4_l && base + 3 < N) {
        *reinterpret_cast<float4*>(logits_out + row_off + base) =
            make_float4(raw[c * 4 + 0], raw[c * 4 + 1], raw[c * 4 + 2], raw[c * 4 + 3]);
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          int const col = base + j;
          if (col < N) logits_out[row_off + col] = raw[c * 4 + j];
        }
      }
    }
  }

  uint32_t keys[kValsPerLane];
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    int const base = c * 128 + lane * 4;
    float4 b4{0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (kHasBias) {
      if (aligned4_b && base + 3 < N) {
        b4 = __ldg(reinterpret_cast<float4 const*>(bias + base));
      } else {
        b4.x = (base + 0 < N) ? __ldg(bias + base + 0) : 0.0f;
        b4.y = (base + 1 < N) ? __ldg(bias + base + 1) : 0.0f;
        b4.z = (base + 2 < N) ? __ldg(bias + base + 2) : 0.0f;
        b4.w = (base + 3 < N) ? __ldg(bias + base + 3) : 0.0f;
      }
    }
    float const bv[4] = {b4.x, b4.y, b4.z, b4.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int const col = base + j;
      int const idx = c * 4 + j;
      if (col < N) {
        float sel = __frcp_rn(__fadd_rn(1.0f, expf(-raw[idx])));
        if constexpr (kHasBias) sel = __fadd_rn(sel, bv[j]);
        // Negative NaNs (e.g. inf - inf) key below -inf padding; clamp to -inf.
        if ((__float_as_uint(sel) & 0x7FFFFFFFu) > 0x7F800000u) sel = -INFINITY;
        keys[idx] = fpval_to_key(sel);
      } else {
        keys[idx] = 0u;
      }
    }
  }

  uint32_t best_key = 0u;
  int best_i = 0;
  int best_col = 1024;
  float best_raw = 0.0f;
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    int const base = c * 128 + lane * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int const i = c * 4 + j;
      if (keys[i] > best_key) {
        best_key = keys[i];
        best_i = i;
        best_col = base + j;
        best_raw = raw[i];
      }
    }
  }

  int my_id = 0;
  float my_logit = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    uint32_t const max_key = __reduce_max_sync(0xFFFFFFFFu, best_key);
    uint32_t const tied = __ballot_sync(0xFFFFFFFFu, best_key == max_key);
    int win_lane;
    if (__popc(tied) == 1) {
      win_lane = __ffs(tied) - 1;
    } else {
      int const cand_col = (best_key == max_key) ? best_col : 1024;
      int const min_col = __reduce_min_sync(0xFFFFFFFFu, cand_col);
      win_lane = __ffs(__ballot_sync(0xFFFFFFFFu, cand_col == min_col)) - 1;
    }
    int const win_id = __shfl_sync(0xFFFFFFFFu, best_col, win_lane);
    float const win_logit = __shfl_sync(0xFFFFFFFFu, best_raw, win_lane);
    if (lane == k) {
      my_id = win_id;
      my_logit = win_logit;
    }
    if (k < 7 && lane == win_lane) {
      int const retire_i = best_i;
      best_key = 0u;
      best_col = 1024;
#pragma unroll
      for (int c = 0; c < kChunks; ++c) {
        int const base = c * 128 + lane * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          int const i = c * 4 + j;
          if (i == retire_i) keys[i] = 0u;
          if (keys[i] > best_key) {
            best_key = keys[i];
            best_i = i;
            best_col = base + j;
            best_raw = raw[i];
          }
        }
      }
    }
  }

  if (lane < 8) {
    float const l = my_logit;
    float const lp = __fsub_rn(fminf(l, 0.0f), log1pf(expf(-fabsf(l))));
    float max_lp = lp;
    max_lp = fmaxf(max_lp, __shfl_xor_sync(0xFFu, max_lp, 4));
    max_lp = fmaxf(max_lp, __shfl_xor_sync(0xFFu, max_lp, 2));
    max_lp = fmaxf(max_lp, __shfl_xor_sync(0xFFu, max_lp, 1));

    float const sh = expf(__fsub_rn(lp, max_lp));
    float const s0 = __shfl_sync(0xFFu, sh, 0);
    float const s1 = __shfl_sync(0xFFu, sh, 1);
    float const s2 = __shfl_sync(0xFFu, sh, 2);
    float const s3 = __shfl_sync(0xFFu, sh, 3);
    float const s4 = __shfl_sync(0xFFu, sh, 4);
    float const s5 = __shfl_sync(0xFFu, sh, 5);
    float const s6 = __shfl_sync(0xFFu, sh, 6);
    float const s7 = __shfl_sync(0xFFu, sh, 7);
    // Match _logsigmoid_renorm8 reduction tree: ((0+2)+(1+3))+((4+6)+(5+7)).
    float const total =
        __fadd_rn(__fadd_rn(__fadd_rn(s0, s2), __fadd_rn(s1, s3)), __fadd_rn(__fadd_rn(s4, s6), __fadd_rn(s5, s7)));
    float w = expf(__fsub_rn(lp, __fadd_rn(max_lp, logf(total))));
    w = __fmul_rn(w, route_scale);
    w = __fmul_rn(w, gscale);

    ids_out[static_cast<int64_t>(row) * 8 + lane] = my_id;
    weights_out[static_cast<int64_t>(row) * 8 + lane] = w;
  }

  sglang::device::PDLTriggerSecondary<kUsePdl>();
}

void route_topk8(
    tvm::ffi::TensorView partials,
    tvm::ffi::TensorView bias,
    tvm::ffi::TensorView logits_out,
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView weights,
    tvm::ffi::TensorView global_scale,
    double route_scale,
    bool has_bias,
    bool write_logits) {
  int const G = static_cast<int>(partials.size(0));
  int const M = static_cast<int>(partials.size(1));
  int const N = static_cast<int>(partials.size(2));
  if (M == 0) return;
  host::RuntimeCheck(G >= 1 && N >= 8 && N <= 512, "Unsupported route_topk8 shape");
  auto const device = partials.device();
  int const chunks = (N + 127) / 128;

  auto dispatch_bools = [&](auto warps_tag, auto chunks_tag) {
    constexpr int kWarpsBlock = decltype(warps_tag)::value;
    constexpr int kC = decltype(chunks_tag)::value;
    dim3 const block(kWarpsBlock * 32);
    dim3 const grid((M + kWarpsBlock - 1) / kWarpsBlock);
    auto launch = [&](auto fn) {
      host::LaunchKernel(grid, block, device)
          .enable_pdl(true)(
              fn,
              static_cast<float const*>(partials.data_ptr()),
              has_bias ? static_cast<float const*>(bias.data_ptr()) : nullptr,
              write_logits ? static_cast<float*>(logits_out.data_ptr()) : nullptr,
              static_cast<int*>(ids.data_ptr()),
              static_cast<float*>(weights.data_ptr()),
              static_cast<float const*>(global_scale.data_ptr()),
              static_cast<float>(route_scale),
              M,
              N,
              G);
    };
    bool const single_g = (G == 1);
    if (single_g) {
      if (has_bias) {
        if (write_logits)
          launch(route_topk8_kernel<kWarpsBlock, kC, true, true, true, true>);
        else
          launch(route_topk8_kernel<kWarpsBlock, kC, true, true, false, true>);
      } else {
        if (write_logits)
          launch(route_topk8_kernel<kWarpsBlock, kC, true, false, true, true>);
        else
          launch(route_topk8_kernel<kWarpsBlock, kC, true, false, false, true>);
      }
    } else {
      if (has_bias) {
        if (write_logits)
          launch(route_topk8_kernel<kWarpsBlock, kC, false, true, true, true>);
        else
          launch(route_topk8_kernel<kWarpsBlock, kC, false, true, false, true>);
      } else {
        if (write_logits)
          launch(route_topk8_kernel<kWarpsBlock, kC, false, false, true, true>);
        else
          launch(route_topk8_kernel<kWarpsBlock, kC, false, false, false, true>);
      }
    }
  };

  auto dispatch_chunks = [&](auto warps_tag) {
    if (chunks == 1)
      dispatch_bools(warps_tag, std::integral_constant<int, 1>{});
    else if (chunks == 2)
      dispatch_bools(warps_tag, std::integral_constant<int, 2>{});
    else if (chunks == 3)
      dispatch_bools(warps_tag, std::integral_constant<int, 3>{});
    else
      dispatch_bools(warps_tag, std::integral_constant<int, 4>{});
  };

  if (M <= 4096)
    dispatch_chunks(std::integral_constant<int, 4>{});
  else
    dispatch_chunks(std::integral_constant<int, 8>{});
}

}  // namespace sglang::inkling2_route
