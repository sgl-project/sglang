// Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/vec.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>

#include <algorithm>
#include <cstdint>

namespace sglang::ernie55 {

__device__ __forceinline__ ulonglong2 moe_ld_relaxed_sys_v2(const void* p) {
  ulonglong2 v;
  asm volatile("ld.relaxed.sys.global.v2.b64 {%0, %1}, [%2];" : "=l"(v.x), "=l"(v.y) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void moe_st_relaxed_sys_v2(void* p, ulonglong2 v) {
  asm volatile("st.relaxed.sys.global.v2.b64 [%0], {%1, %2};" ::"l"(p), "l"(v.x), "l"(v.y) : "memory");
}

__device__ __forceinline__ void moe_st_global_v2(void* p, ulonglong2 v) {
  asm volatile("st.global.v2.b64 [%0], {%1, %2};" ::"l"(p), "l"(v.x), "l"(v.y) : "memory");
}

template <uint32_t kTopK>
__device__ __forceinline__ ulonglong2 moe_combine_vec(
    const bf16_t* __restrict__ down_output,
    const int32_t* __restrict__ src2dst,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    uint32_t token,
    uint32_t hvec,
    uint32_t hidden) {
  using namespace device;
  using vec_t = AlignedVector<bf16x2_t, 4>;

  const int32_t* ids = topk_ids + static_cast<int64_t>(token) * kTopK;
  const int32_t* dst = src2dst + static_cast<int64_t>(token) * kTopK;
  const float* w = topk_weights + static_cast<int64_t>(token) * kTopK;

  vec_t in[kTopK];
  float wk[kTopK];
#pragma unroll
  for (uint32_t k = 0; k < kTopK; ++k) {
    const bool ok = ids[k] >= 0;
    const int64_t row = ok ? dst[k] : 0;
    in[k].load(down_output + row * static_cast<int64_t>(hidden), hvec);
    wk[k] = ok ? w[k] : 0.0f;
  }
  fp32x2_t acc[4] = {};
#pragma unroll
  for (uint32_t k = 0; k < kTopK; ++k) {
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      const auto p = cast<fp32x2_t>(in[k][j]);
      acc[j].x = fmaf(p.x, wk[k], acc[j].x);
      acc[j].y = fmaf(p.y, wk[k], acc[j].y);
    }
  }
  vec_t out;
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    out[j] = cast<bf16x2_t>(acc[j]);
  }
  return *reinterpret_cast<const ulonglong2*>(&out);
}

__device__ __forceinline__ ulonglong2 moe_reduce_bf16_v2(const ulonglong2* pkts, uint32_t world_size) {
  float2 acc[4];
  {
    const auto* b = reinterpret_cast<const __nv_bfloat162*>(&pkts[0]);
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) acc[j] = __bfloat1622float2(b[j]);
  }
  for (uint32_t s = 1; s < world_size; ++s) {
    const auto* b = reinterpret_cast<const __nv_bfloat162*>(&pkts[s]);
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      const float2 v = __bfloat1622float2(b[j]);
      acc[j].x += v.x;
      acc[j].y += v.y;
    }
  }
  ulonglong2 res;
  auto* dst = reinterpret_cast<__nv_bfloat162*>(&res);
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    dst[j] = __float22bfloat162_rn(acc[j]);
  }
  return res;
}

template <uint32_t kWorldSize>
struct MoeCombinePushParams {
  const bf16_t* __restrict__ down_output;
  const int32_t* __restrict__ src2dst;
  const int32_t* __restrict__ topk_ids;
  const float* __restrict__ topk_weights;
  const bf16_t* __restrict__ shared_in;
  bf16_t* __restrict__ routed_out;
  bf16_t* __restrict__ shared_out;
  uint8_t* push_slots[kWorldSize];
  int64_t* epoch;
  int64_t slot_bytes;
  uint32_t num_tokens;
  uint32_t routed_hidden;
  uint32_t routed_row_vecs;
  uint32_t routed_vecs;
  uint32_t total_vecs;
  uint32_t rank;
};

template <uint32_t kWorldSize, bool kUsePDL, uint32_t kTopK>
__global__ __launch_bounds__(256, 1) void moe_combine_push_kernel(
    const __grid_constant__ MoeCombinePushParams<kWorldSize> p) {
  using namespace device;

  const uint32_t tx = threadIdx.x;
  const uint32_t bx = blockIdx.x;
  const uint32_t nblocks = gridDim.x;
  const uint32_t global_tid = bx * blockDim.x + tx;
  const uint32_t stride = nblocks * blockDim.x;

  PDLWaitPrimary<kUsePDL>();

  if constexpr (kWorldSize == 1) {
    for (uint32_t vid = global_tid; vid < p.routed_vecs; vid += stride) {
      const uint32_t tok = vid / p.routed_row_vecs;
      const uint32_t hvec = vid % p.routed_row_vecs;
      const ulonglong2 pkt =
          moe_combine_vec<kTopK>(p.down_output, p.src2dst, p.topk_ids, p.topk_weights, tok, hvec, p.routed_hidden);
      moe_st_global_v2(p.routed_out + static_cast<int64_t>(vid) * 8, pkt);
    }
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  const int64_t epoch = *p.epoch;
  const int64_t phase_off = ((epoch >> 32) & 1) * p.slot_bytes * kWorldSize;
  const int64_t my_send_off = phase_off + static_cast<int64_t>(p.rank) * p.slot_bytes;

  for (uint32_t vid = global_tid; vid < p.total_vecs; vid += stride) {
    ulonglong2 pkt;
    if (vid < p.routed_vecs) {
      const uint32_t tok = vid / p.routed_row_vecs;
      const uint32_t hvec = vid % p.routed_row_vecs;
      pkt = moe_combine_vec<kTopK>(p.down_output, p.src2dst, p.topk_ids, p.topk_weights, tok, hvec, p.routed_hidden);
    } else {
      const uint32_t svid = vid - p.routed_vecs;
      pkt = *reinterpret_cast<const ulonglong2*>(p.shared_in + static_cast<int64_t>(svid) * 8);
    }
    if (pkt.x == 0ull) pkt.x = 0x8000ull;
    if (pkt.y == 0ull) pkt.y = 0x8000ull;
    const int64_t byte_off = my_send_off + static_cast<int64_t>(vid) * 16;
#pragma unroll
    for (uint32_t w = 0; w < kWorldSize; ++w) {
      moe_st_relaxed_sys_v2(p.push_slots[w] + byte_off, pkt);
    }
  }

  PDLTriggerSecondary<kUsePDL>();

  const ulonglong2 zero_pkt = make_ulonglong2(0ull, 0ull);
  uint8_t* recv_base = p.push_slots[p.rank] + phase_off;

  for (uint32_t vid = global_tid; vid < p.total_vecs; vid += stride) {
    ulonglong2 pkts[kWorldSize];
    uint32_t pending = 0;
#pragma unroll
    for (uint32_t s = 0; s < kWorldSize; ++s) {
      const void* addr = recv_base + static_cast<int64_t>(s) * p.slot_bytes + static_cast<int64_t>(vid) * 16;
      pkts[s] = moe_ld_relaxed_sys_v2(addr);
      if (pkts[s].x == 0ull || pkts[s].y == 0ull) pending |= (1u << s);
    }
    while (pending != 0) {
#pragma unroll
      for (uint32_t s = 0; s < kWorldSize; ++s) {
        if (pending & (1u << s)) {
          const void* addr = recv_base + static_cast<int64_t>(s) * p.slot_bytes + static_cast<int64_t>(vid) * 16;
          pkts[s] = moe_ld_relaxed_sys_v2(addr);
          if (pkts[s].x != 0ull && pkts[s].y != 0ull) pending &= ~(1u << s);
        }
      }
    }
    const ulonglong2 out_pkt = moe_reduce_bf16_v2(pkts, kWorldSize);
    if (vid < p.routed_vecs) {
      moe_st_global_v2(p.routed_out + static_cast<int64_t>(vid) * 8, out_pkt);
    } else {
      const uint32_t svid = vid - p.routed_vecs;
      moe_st_global_v2(p.shared_out + static_cast<int64_t>(svid) * 8, out_pkt);
    }
#pragma unroll
    for (uint32_t s = 0; s < kWorldSize; ++s) {
      void* addr = recv_base + static_cast<int64_t>(s) * p.slot_bytes + static_cast<int64_t>(vid) * 16;
      moe_st_global_v2(addr, zero_pkt);
    }
  }

  __syncthreads();
  if (tx == 0) {
    const int64_t commit = 1 + (bx == 0 ? ((1ll << 32) - static_cast<int64_t>(nblocks)) : 0ll);
    atomicAdd(reinterpret_cast<unsigned long long*>(p.epoch), static_cast<unsigned long long>(commit));
  }
}

template <uint32_t kWorldSize, bool kUsePDL, uint32_t kTopK>
struct MoeCombinePushKernel {
  static void run(
      tvm::ffi::TensorView down_output,
      tvm::ffi::TensorView src2dst,
      tvm::ffi::TensorView topk_ids,
      tvm::ffi::TensorView topk_weights,
      tvm::ffi::TensorView shared_in,
      tvm::ffi::TensorView routed_out,
      tvm::ffi::TensorView shared_out,
      tvm::ffi::TensorView peer_ptrs,
      tvm::ffi::TensorView epoch,
      int64_t rank,
      int64_t slot_bytes,
      int64_t fuse_shared,
      int64_t num_blocks) {
    using namespace host;
    const uint32_t num_tokens = static_cast<uint32_t>(routed_out.size(0));
    const uint32_t routed_hidden = static_cast<uint32_t>(routed_out.size(1));
    if (num_tokens == 0) return;
    RuntimeCheck(routed_hidden % 8 == 0, "routed_hidden must be divisible by 8");
    const uint32_t routed_row_vecs = routed_hidden / 8u;
    const uint32_t routed_vecs = num_tokens * routed_row_vecs;
    uint32_t shared_vecs = 0;
    if (fuse_shared != 0 && kWorldSize > 1) {
      const uint32_t sh_hidden = static_cast<uint32_t>(shared_in.size(1));
      RuntimeCheck(sh_hidden % 8 == 0, "shared_hidden must be divisible by 8");
      shared_vecs = num_tokens * (sh_hidden / 8u);
    }
    const uint32_t total_vecs = routed_vecs + shared_vecs;
    if constexpr (kWorldSize > 1) {
      RuntimeCheck(peer_ptrs.numel() == static_cast<int64_t>(kWorldSize), "peer_ptrs size mismatch");
      RuntimeCheck(static_cast<int64_t>(total_vecs) * 16 <= slot_bytes, "moe_combine_push slot_bytes too small");
    }

    MoeCombinePushParams<kWorldSize> p{};
    p.down_output = static_cast<const bf16_t*>(down_output.data_ptr());
    p.src2dst = static_cast<const int32_t*>(src2dst.data_ptr());
    p.topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr());
    p.topk_weights = static_cast<const float*>(topk_weights.data_ptr());
    p.shared_in = static_cast<const bf16_t*>(shared_in.data_ptr());
    p.routed_out = static_cast<bf16_t*>(routed_out.data_ptr());
    p.shared_out = static_cast<bf16_t*>(shared_out.data_ptr());
    if constexpr (kWorldSize > 1) {
      const auto* ptrs = static_cast<const int64_t*>(peer_ptrs.data_ptr());
      for (uint32_t i = 0; i < kWorldSize; ++i) p.push_slots[i] = reinterpret_cast<uint8_t*>(ptrs[i]);
      p.epoch = static_cast<int64_t*>(epoch.data_ptr());
    }
    p.slot_bytes = slot_bytes;
    p.num_tokens = num_tokens;
    p.routed_hidden = routed_hidden;
    p.routed_row_vecs = routed_row_vecs;
    p.routed_vecs = routed_vecs;
    p.total_vecs = total_vecs;
    p.rank = static_cast<uint32_t>(rank);

    const uint32_t grid = static_cast<uint32_t>(std::max<int64_t>(1, num_blocks));
    LaunchKernel(grid, 256u, down_output.device())
        .enable_pdl(kUsePDL)(moe_combine_push_kernel<kWorldSize, kUsePDL, kTopK>, p);
  }
};

}  // namespace sglang::ernie55
