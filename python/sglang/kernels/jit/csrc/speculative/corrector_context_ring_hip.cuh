// Fused HIP kernel for Domino corrector ring-buffer cross-attention on ROCm.
// Uses 512 threads (64 x 8-lane sub-groups) per (request, head), bf16x4 (uint2)
// KV loads, float4 cos/sin loads, 3-step 8-lane DPP dot reductions, hardware
// v_exp_f32 via pre-scaled Q * log2(e), single-wave 64-lane parallel softmax
// scaling + 8-wave parallel LDS merge, and stream-pair fusion for streams == 2
// (loads and rotates ring_kv once for both streams on layer 0).
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {
namespace corrector_context_ring_hip {

constexpr int kHalf = 32;          // head_dim = 64 (Kimi-K3.1 Domino corrector)
constexpr int kLanesPerTok = 8;    // 8 lanes per token (each handles 4 left + 4 right dims)
constexpr int kGroups = 64;        // 64 x 8-lane sub-groups = 512 threads/CTA
constexpr int kThreads = kGroups * kLanesPerTok;
constexpr int kWaves = kThreads / 64;
constexpr float kLog2E = 1.4426950408889634f;

struct Params {
  const __bf16* query;        // [bs * streams, width]
  const __bf16* ring_kv;      // [1 + req_pool_rows * window, layers, 2 * width]
  const void* req_pool_idx;   // [bs] int32 or int64
  const void* anchor_pos;     // [bs] int32 or int64 (strided by anchor_stride)
  const void* min_pos;        // [req_pool_rows] int32 or int64
  const float* cos_tbl;       // [window, 32] fp32
  const float* sin_tbl;       // [window, 32] fp32
  __bf16* out;                // [bs * streams, width]
  int64_t anchor_stride;
  int width;
  int heads;
  int window;
  int layers;
  int layer;
  int req_is_i64;
  int anchor_is_i64;
  int floor_is_i64;
};

__device__ __forceinline__ int64_t load_index(const void* ptr, int64_t idx, int is_i64) {
  return is_i64 ? static_cast<const int64_t*>(ptr)[idx]
                : static_cast<int64_t>(static_cast<const int32_t*>(ptr)[idx]);
}

__device__ __forceinline__ void load_bf16x4_f32(
    const __bf16* __restrict__ ptr, float& a0, float& a1, float& a2, float& a3) {
  const uint2 w = *reinterpret_cast<const uint2*>(ptr);
  a0 = __uint_as_float(w.x << 16);
  a1 = __uint_as_float(w.x & 0xFFFF0000u);
  a2 = __uint_as_float(w.y << 16);
  a3 = __uint_as_float(w.y & 0xFFFF0000u);
}

__device__ __forceinline__ float subgrp8_sum(float v) {
  v += __shfl_xor(v, 4, 8);
  v += __shfl_xor(v, 2, 8);
  v += __shfl_xor(v, 1, 8);
  return v;
}

__device__ __forceinline__ float fast_exp2(float x) {
#ifdef __HIP_PLATFORM_AMD__
  return __builtin_amdgcn_exp2f(x);
#else
  return exp2f(x);
#endif
}

__device__ __forceinline__ void online_update(
    float score,
    float vl0,
    float vl1,
    float vl2,
    float vl3,
    float vr0,
    float vr1,
    float vr2,
    float vr3,
    float& top,
    float& total,
    float& al0,
    float& al1,
    float& al2,
    float& al3,
    float& ar0,
    float& ar1,
    float& ar2,
    float& ar3) {
  if (score > top) {
    const float carry = (top == -INFINITY) ? 0.0f : fast_exp2(top - score);
    al0 = fmaf(al0, carry, vl0);
    al1 = fmaf(al1, carry, vl1);
    al2 = fmaf(al2, carry, vl2);
    al3 = fmaf(al3, carry, vl3);
    ar0 = fmaf(ar0, carry, vr0);
    ar1 = fmaf(ar1, carry, vr1);
    ar2 = fmaf(ar2, carry, vr2);
    ar3 = fmaf(ar3, carry, vr3);
    total = fmaf(total, carry, 1.0f);
    top = score;
  } else {
    const float w = fast_exp2(score - top);
    al0 = fmaf(w, vl0, al0);
    al1 = fmaf(w, vl1, al1);
    al2 = fmaf(w, vl2, al2);
    al3 = fmaf(w, vl3, al3);
    ar0 = fmaf(w, vr0, ar0);
    ar1 = fmaf(w, vr1, ar1);
    ar2 = fmaf(w, vr2, ar2);
    ar3 = fmaf(w, vr3, ar3);
    total += w;
  }
}

__device__ __forceinline__ void merge_and_store(
    int tid,
    int grp,
    int d4,
    int d0,
    float top,
    float total,
    float al0,
    float al1,
    float al2,
    float al3,
    float ar0,
    float ar1,
    float ar2,
    float ar3,
    float* __restrict__ s_top,
    float* __restrict__ s_tot,
    float* __restrict__ s_sc,
    float s_kv[kGroups][2 * kHalf],
    float s_part[kWaves][2 * kHalf],
    __bf16* __restrict__ out_ptr) {
  if (d4 == 0) {
    s_top[grp] = top;
    s_tot[grp] = total;
  }
  *reinterpret_cast<float4*>(&s_kv[grp][d0]) = make_float4(al0, al1, al2, al3);
  *reinterpret_cast<float4*>(&s_kv[grp][kHalf + d0]) = make_float4(ar0, ar1, ar2, ar3);
  __syncthreads();

  // Wave 0 (64 lanes = all 64 groups): reduce g_top, compute 64 exp2 scales in
  // parallel (1 hardware v_exp_f32), reduce g_tot, and fold 1/g_tot into s_sc.
  if (tid < 64) {
    const float my_top = s_top[tid];
    float g_top = my_top;
#pragma unroll
    for (int off = 32; off >= 1; off >>= 1) {
      g_top = fmaxf(g_top, __shfl_xor(g_top, off, 64));
    }
    const float my_sc =
        (my_top != -INFINITY && g_top != -INFINITY) ? fast_exp2(my_top - g_top) : 0.0f;
    float g_tot = s_tot[tid] * my_sc;
#pragma unroll
    for (int off = 32; off >= 1; off >>= 1) {
      g_tot += __shfl_xor(g_tot, off, 64);
    }
    const float inv = (g_tot > 0.0f) ? (1.0f / g_tot) : 0.0f;
    s_sc[tid] = my_sc * inv;
  }
  __syncthreads();

  // All 8 waves reduce 8 groups each across all 64 head dims in parallel.
  const int w = tid >> 6;
  const int d = tid & 63;
  const int g_base = w * 8;
  float part = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    part = fmaf(s_kv[g_base + k][d], s_sc[g_base + k], part);
  }
  s_part[w][d] = part;
  __syncthreads();

  if (tid < 64) {
    const float o = s_part[0][tid] + s_part[1][tid] + s_part[2][tid] + s_part[3][tid] +
                    s_part[4][tid] + s_part[5][tid] + s_part[6][tid] + s_part[7][tid];
    out_ptr[tid] = static_cast<__bf16>(o);
  }
}

template <int kStreams>
__global__ __launch_bounds__(kThreads) void corrector_context_ring_kernel(const Params p) {
  __shared__ float s_top[kGroups];
  __shared__ float s_tot[kGroups];
  __shared__ float s_sc[kGroups];
  __shared__ float s_kv[kGroups][2 * kHalf];
  __shared__ float s_part[kWaves][2 * kHalf];

  const int pid = static_cast<int>(blockIdx.x);
  const int head = pid % p.heads;
  const int request = pid / p.heads;

  const int tid = static_cast<int>(threadIdx.x);
  const int grp = tid >> 3;  // 0..63
  const int d4 = tid & 7;    // 0..7 -> dims (4*d4 .. 4*d4+3)
  const int d0 = d4 * 4;

  const int64_t row0 = static_cast<int64_t>(request) * kStreams;
  const __bf16* q0_ptr = p.query + row0 * p.width + head * (2 * kHalf);
  float q0_l0, q0_l1, q0_l2, q0_l3, q0_r0, q0_r1, q0_r2, q0_r3;
  load_bf16x4_f32(q0_ptr + d0, q0_l0, q0_l1, q0_l2, q0_l3);
  load_bf16x4_f32(q0_ptr + kHalf + d0, q0_r0, q0_r1, q0_r2, q0_r3);
  q0_l0 *= kLog2E;
  q0_l1 *= kLog2E;
  q0_l2 *= kLog2E;
  q0_l3 *= kLog2E;
  q0_r0 *= kLog2E;
  q0_r1 *= kLog2E;
  q0_r2 *= kLog2E;
  q0_r3 *= kLog2E;

  float q1_l0 = 0.0f, q1_l1 = 0.0f, q1_l2 = 0.0f, q1_l3 = 0.0f;
  float q1_r0 = 0.0f, q1_r1 = 0.0f, q1_r2 = 0.0f, q1_r3 = 0.0f;
  if constexpr (kStreams == 2) {
    const __bf16* q1_ptr = q0_ptr + p.width;
    load_bf16x4_f32(q1_ptr + d0, q1_l0, q1_l1, q1_l2, q1_l3);
    load_bf16x4_f32(q1_ptr + kHalf + d0, q1_r0, q1_r1, q1_r2, q1_r3);
    q1_l0 *= kLog2E;
    q1_l1 *= kLog2E;
    q1_l2 *= kLog2E;
    q1_l3 *= kLog2E;
    q1_r0 *= kLog2E;
    q1_r1 *= kLog2E;
    q1_r2 *= kLog2E;
    q1_r3 *= kLog2E;
  }

  const int64_t req_idx = load_index(p.req_pool_idx, request, p.req_is_i64);
  const int64_t anchor = load_index(p.anchor_pos, request * p.anchor_stride, p.anchor_is_i64);
  const int64_t floor_pos = load_index(p.min_pos, req_idx, p.floor_is_i64);
  const int64_t base_pos = anchor - p.window;
  const bool all_valid = base_pos >= floor_pos;

  const int64_t row_stride = static_cast<int64_t>(p.layers) * 2 * p.width;
  const __bf16* req_base = p.ring_kv + (1 + req_idx * p.window) * row_stride +
                           static_cast<int64_t>(p.layer) * 2 * p.width + head * (2 * kHalf);
  const int64_t win_mask = p.window - 1;

  float top0 = -INFINITY, tot0 = 0.0f;
  float a0_l0 = 0.0f, a0_l1 = 0.0f, a0_l2 = 0.0f, a0_l3 = 0.0f;
  float a0_r0 = 0.0f, a0_r1 = 0.0f, a0_r2 = 0.0f, a0_r3 = 0.0f;

  float top1 = -INFINITY, tot1 = 0.0f;
  float a1_l0 = 0.0f, a1_l1 = 0.0f, a1_l2 = 0.0f, a1_l3 = 0.0f;
  float a1_r0 = 0.0f, a1_r1 = 0.0f, a1_r2 = 0.0f, a1_r3 = 0.0f;

  auto process_token = [&](int idx, bool pow2_win) __attribute__((always_inline)) {
    const int64_t pos = base_pos + idx;
    if (all_valid || pos >= floor_pos) {
      const int64_t ring_slot =
          pow2_win ? (pos & win_mask) : (((pos % p.window) + p.window) % p.window);
      const __bf16* kv = req_base + ring_slot * row_stride;
      float kl0, kl1, kl2, kl3, kr0, kr1, kr2, kr3;
      load_bf16x4_f32(kv + d0, kl0, kl1, kl2, kl3);
      load_bf16x4_f32(kv + kHalf + d0, kr0, kr1, kr2, kr3);
      const int64_t cs_off = static_cast<int64_t>(idx) * kHalf + d0;
      const float4 cv = *reinterpret_cast<const float4*>(p.cos_tbl + cs_off);
      const float4 sv = *reinterpret_cast<const float4*>(p.sin_tbl + cs_off);
      // Issue V loads before RoPE + DPP shuffle so L2 latency overlaps ALU.
      float vl0, vl1, vl2, vl3, vr0, vr1, vr2, vr3;
      load_bf16x4_f32(kv + p.width + d0, vl0, vl1, vl2, vl3);
      load_bf16x4_f32(kv + p.width + kHalf + d0, vr0, vr1, vr2, vr3);

      const float rk_l0 = fmaf(kl0, cv.x, -kr0 * sv.x);
      const float rk_l1 = fmaf(kl1, cv.y, -kr1 * sv.y);
      const float rk_l2 = fmaf(kl2, cv.z, -kr2 * sv.z);
      const float rk_l3 = fmaf(kl3, cv.w, -kr3 * sv.w);
      const float rk_r0 = fmaf(kr0, cv.x, kl0 * sv.x);
      const float rk_r1 = fmaf(kr1, cv.y, kl1 * sv.y);
      const float rk_r2 = fmaf(kr2, cv.z, kl2 * sv.z);
      const float rk_r3 = fmaf(kr3, cv.w, kl3 * sv.w);

      float prod0 = q0_l0 * rk_l0;
      prod0 = fmaf(q0_l1, rk_l1, prod0);
      prod0 = fmaf(q0_l2, rk_l2, prod0);
      prod0 = fmaf(q0_l3, rk_l3, prod0);
      prod0 = fmaf(q0_r0, rk_r0, prod0);
      prod0 = fmaf(q0_r1, rk_r1, prod0);
      prod0 = fmaf(q0_r2, rk_r2, prod0);
      prod0 = fmaf(q0_r3, rk_r3, prod0);
      const float score0 = subgrp8_sum(prod0);

      online_update(
          score0, vl0, vl1, vl2, vl3, vr0, vr1, vr2, vr3,
          top0, tot0, a0_l0, a0_l1, a0_l2, a0_l3, a0_r0, a0_r1, a0_r2, a0_r3);

      if constexpr (kStreams == 2) {
        float prod1 = q1_l0 * rk_l0;
        prod1 = fmaf(q1_l1, rk_l1, prod1);
        prod1 = fmaf(q1_l2, rk_l2, prod1);
        prod1 = fmaf(q1_l3, rk_l3, prod1);
        prod1 = fmaf(q1_r0, rk_r0, prod1);
        prod1 = fmaf(q1_r1, rk_r1, prod1);
        prod1 = fmaf(q1_r2, rk_r2, prod1);
        prod1 = fmaf(q1_r3, rk_r3, prod1);
        const float score1 = subgrp8_sum(prod1);

        online_update(
            score1, vl0, vl1, vl2, vl3, vr0, vr1, vr2, vr3,
            top1, tot1, a1_l0, a1_l1, a1_l2, a1_l3, a1_r0, a1_r1, a1_r2, a1_r3);
      }
    }
  };

  if (p.window == 256) {
#pragma unroll 4
    for (int iter = 0; iter < 4; ++iter) {
      process_token(grp + iter * kGroups, true);
    }
  } else {
    const bool pow2_win = (p.window & (p.window - 1)) == 0;
    for (int idx = grp; idx < p.window; idx += kGroups) {
      process_token(idx, pow2_win);
    }
  }

  __bf16* out0_ptr = p.out + row0 * p.width + head * (2 * kHalf);
  merge_and_store(
      tid, grp, d4, d0, top0, tot0,
      a0_l0, a0_l1, a0_l2, a0_l3, a0_r0, a0_r1, a0_r2, a0_r3,
      s_top, s_tot, s_sc, s_kv, s_part, out0_ptr);

  if constexpr (kStreams == 2) {
    __syncthreads();
    merge_and_store(
        tid, grp, d4, d0, top1, tot1,
        a1_l0, a1_l1, a1_l2, a1_l3, a1_r0, a1_r1, a1_r2, a1_r3,
        s_top, s_tot, s_sc, s_kv, s_part, out0_ptr + p.width);
  }
}

}  // namespace corrector_context_ring_hip

struct CorrectorContextRingHipKernel {
  static void run(
      const tvm::ffi::TensorView query,         // [bs, streams, width] bf16
      const tvm::ffi::TensorView ring_kv,       // [rows, layers, 2 * width] bf16
      const tvm::ffi::TensorView req_pool_idx,  // [bs] int32/int64
      const tvm::ffi::TensorView anchor_pos,    // [bs] int32/int64
      const tvm::ffi::TensorView min_pos,       // [req_pool_rows] int32/int64
      const tvm::ffi::TensorView cos_tbl,       // [window, 32] fp32
      const tvm::ffi::TensorView sin_tbl,       // [window, 32] fp32
      const tvm::ffi::TensorView out,           // [bs, streams, width] bf16
      const int64_t window,
      const int64_t layer,
      const int64_t heads) {
    using namespace host;
    namespace k = corrector_context_ring_hip;
    const int64_t bs = query.size(0);
    const int64_t streams = query.size(1);
    const int64_t width = query.size(2);
    RuntimeCheck(streams == 1 || streams == 2, "streams must be 1 or 2");
    RuntimeCheck(width == heads * 2 * k::kHalf, "head_dim must be 64");
    RuntimeCheck(query.is_contiguous() && ring_kv.is_contiguous() && out.is_contiguous(), "contiguous");
    RuntimeCheck(cos_tbl.is_contiguous() && sin_tbl.is_contiguous(), "cos/sin contiguous");
    RuntimeCheck(req_pool_idx.is_contiguous() && min_pos.is_contiguous(), "indices contiguous");
    if (bs == 0) return;

    k::Params p{};
    p.query = static_cast<const __bf16*>(query.data_ptr());
    p.ring_kv = static_cast<const __bf16*>(ring_kv.data_ptr());
    p.req_pool_idx = req_pool_idx.data_ptr();
    p.anchor_pos = anchor_pos.data_ptr();
    p.min_pos = min_pos.data_ptr();
    p.cos_tbl = static_cast<const float*>(cos_tbl.data_ptr());
    p.sin_tbl = static_cast<const float*>(sin_tbl.data_ptr());
    p.out = static_cast<__bf16*>(out.data_ptr());
    p.anchor_stride = anchor_pos.stride(0);
    p.width = static_cast<int>(width);
    p.heads = static_cast<int>(heads);
    p.window = static_cast<int>(window);
    p.layers = static_cast<int>(ring_kv.size(1));
    p.layer = static_cast<int>(layer);
    p.req_is_i64 = (req_pool_idx.dtype().bits == 64) ? 1 : 0;
    p.anchor_is_i64 = (anchor_pos.dtype().bits == 64) ? 1 : 0;
    p.floor_is_i64 = (min_pos.dtype().bits == 64) ? 1 : 0;

    const uint32_t grid = static_cast<uint32_t>(bs * heads);
    if (streams == 2) {
      LaunchKernel(grid, k::kThreads, query.device())(k::corrector_context_ring_kernel<2>, p);
    } else {
      LaunchKernel(grid, k::kThreads, query.device())(k::corrector_context_ring_kernel<1>, p);
    }
  }
};

}  // namespace sglang
