// SPDX-License-Identifier: Apache-2.0
// Hopper SM90 compact Marlin MoE support kernels:
//   1. decode_route: 1-CTA local counting sort + 16-row m_block scheduler.
//   2. prefill_route_gather: 3-stage local counting sort + coalesced 128-bit gather.
//   3. fake_quantize_{nvfp4,mxfp8}: single-pass register-resident activation fake quant.
//   4. swiglu_fake_quantize_compact_{nvfp4,mxfp8}: single-pass SwiGLU + fake quant over
//      compact sorted local rows [0, local_rows).
//   5. sorted_partial: exact top-k order FP32 reduction into BF16 or FP32 AllReduce buffer.

#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <algorithm>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <type_traits>

namespace sglang::marlin_moe_ops_sm90 {

constexpr int kMaxLocalExperts = 128;
constexpr int kMaxDecodeIds = 4096;
constexpr int kDecodeRouteThreads = 512;
constexpr int kDecodeRouteWarps = kDecodeRouteThreads / 32;
constexpr int kPrefillTiles = 128;
constexpr int kPrefillThreads = 256;
constexpr int kPrefillWarps = kPrefillThreads / 32;
constexpr int kMaxTopK = 32;
constexpr float kFltMax = 3.4028234663852886e38f;

__device__ __forceinline__ float round_bf16(float v) {
  return __bfloat162float(__float2bfloat16_rn(v));
}

// Bitwise match to _e2m1_round in inkling2_experts_sm90.py.
__device__ __forceinline__ float e2m1_round(float x) {
  const float a = fabsf(x);
  float r;
  if (a <= 0.25f) {
    r = 0.0f;
  } else if (a < 0.75f) {
    r = 0.5f;
  } else if (a <= 1.25f) {
    r = 1.0f;
  } else if (a < 1.75f) {
    r = 1.5f;
  } else if (a <= 2.5f) {
    r = 2.0f;
  } else if (a < 3.5f) {
    r = 3.0f;
  } else if (a <= 5.0f) {
    r = 4.0f;
  } else {
    r = 6.0f;
  }
  return x < 0.0f ? -r : r;
}

__device__ __forceinline__ void e4m3_round_pair(float v0, float v1, float& o0, float& o1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint16_t packed;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(v1), "f"(v0));
  uint32_t halves;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(halves) : "h"(packed));
  o0 = __half2float(__ushort_as_half(static_cast<uint16_t>(halves & 0xFFFFu)));
  o1 = __half2float(__ushort_as_half(static_cast<uint16_t>(halves >> 16)));
#else
  o0 = v0;
  o1 = v1;
#endif
}

// Bitwise match to _capped_swiglu in kernels/ops/moe/inkling2_moe.py.
__device__ __forceinline__ float capped_swiglu(float gate, float up, float gamma, float gate_cap, float up_cap) {
  float sigmoid;
  asm("{ .reg .f32 t; mul.rn.f32 t, %1, 0fBFB8AA3B; "
      "ex2.approx.ftz.f32 t, t; add.rn.f32 t, t, 0f3F800000; "
      "rcp.approx.ftz.f32 %0, t; }"
      : "=f"(sigmoid)
      : "f"(gate));
  if (gate_cap > 0.0f) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(__fdiv_rn(gate, gate_cap)));
    gate = __fmul_rn(gate_cap, t);
  }
  if (up_cap > 0.0f) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(__fdiv_rn(up, up_cap)));
    up = __fmul_rn(up_cap, t);
  }
  return __fmul_rn(__fmul_rn(__fmul_rn(gate, sigmoid), up), gamma);
}

// Lanes of the warp holding the same key in [0, 255].
__device__ __forceinline__ unsigned same_lanes_8bit(int key) {
  unsigned same = 0xFFFFFFFFu;
#pragma unroll
  for (int bit = 0; bit < 8; ++bit) {
    const bool set = ((key >> bit) & 1) != 0;
    const unsigned lanes = __ballot_sync(0xFFFFFFFFu, set);
    same &= set ? lanes : ~lanes;
  }
  return same;
}

// Exclusive prefix sum over arr[0..count-1] (count <= 128) performed by warp 0,
// storing the total at arr[count].
__device__ __forceinline__ void warp0_exclusive_scan_128(int* arr, int count) {
  const int lane = static_cast<int>(threadIdx.x);
  int base = 0;
  for (int c = 0; c < count; c += 32) {
    const int idx = c + lane;
    const int v = idx < count ? arr[idx] : 0;
    int x = v;
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
      const int y = __shfl_up_sync(0xFFFFFFFFu, x, s);
      if (lane >= s) x += y;
    }
    if (idx < count) {
      arr[idx] = base + (x - v);
    }
    const int chunk_total = __shfl_sync(0xFFFFFFFFu, x, 31);
    base += chunk_total;
  }
  if (lane == 0) {
    arr[count] = base;
  }
}

// Block-wide max reduction using ping-pong shared buffer red[2][32].
__device__ __forceinline__ float block_max_reduce(float v, float* red) {
#pragma unroll
  for (int s = 16; s >= 1; s >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, s));
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int num_warps = blockDim.x >> 5;
  if (lane == 0) {
    red[warp] = v;
  }
  __syncthreads();
  float out = red[0];
#pragma unroll
  for (int w = 1; w < 32; ++w) {
    if (w < num_warps) {
      out = fmaxf(out, red[w]);
    }
  }
  return out;
}

// NVFP4 fake-quantize of E values (E in {4, 8}), with 16 / E consecutive lanes
// forming one 16-value block. Matches _nvfp4_values bitwise.
template <int E>
__device__ __forceinline__ void
nvfp4_fake_quant_part(const float (&x)[E], float amax, float block_max, float (&out)[E]) {
  static_assert(E == 4 || E == 8);
  const float encoder = fminf(__fdiv_rn(1536.0f, amax), kFltMax);
  const float decoder = __fdiv_rn(1.0f, encoder);
  const float outer = __fmul_rn(amax, static_cast<float>(1.0 / 1536.0));
  float scale6, scale4;
  e4m3_round_pair(
      fminf(__fmul_rn(block_max, __fmul_rn(encoder, static_cast<float>(1.0 / 6.0))), 448.0f),
      fminf(__fmul_rn(block_max, __fmul_rn(encoder, 0.25f)), 448.0f),
      scale6,
      scale4);
  const float inverse6 = fminf(__fdiv_rn(1.0f, __fmul_rn(scale6, decoder)), kFltMax);
  const float inverse4 = fminf(__fdiv_rn(1.0f, __fmul_rn(scale4, decoder)), kFltMax);
  float rec6[E], rec4[E];
  float err6[E], err4[E];
#pragma unroll
  for (int i = 0; i < E; ++i) {
    const float r6 = __fmul_rn(e2m1_round(__fmul_rn(x[i], inverse6)), scale6);
    const float r4 = __fmul_rn(e2m1_round(__fmul_rn(x[i], inverse4)), scale4);
    rec6[i] = r6;
    rec4[i] = r4;
    err6[i] = fabsf(__fsub_rn(__fmul_rn(r6, outer), x[i]));
    err4[i] = fabsf(__fsub_rn(__fmul_rn(r4, outer), x[i]));
  }
#pragma unroll
  for (int width = E / 2; width >= 1; width >>= 1) {
#pragma unroll
    for (int i = 0; i < width; ++i) {
      err6[i] = __fadd_rn(err6[2 * i], err6[2 * i + 1]);
      err4[i] = __fadd_rn(err4[2 * i], err4[2 * i + 1]);
    }
  }
#pragma unroll
  for (int s = 1; s < 16 / E; s <<= 1) {
    err6[0] = __fadd_rn(err6[0], __shfl_xor_sync(0xFFFFFFFFu, err6[0], s));
    err4[0] = __fadd_rn(err4[0], __shfl_xor_sync(0xFFFFFFFFu, err4[0], s));
  }
  const bool choose4 = err4[0] < err6[0];
#pragma unroll
  for (int i = 0; i < E; ++i) {
    out[i] = choose4 ? rec4[i] : rec6[i];
  }
}

// MXFP8 fake-quantize of E values (E in {4, 8}), with 32 / E consecutive lanes
// forming one 32-value block. Matches _mxfp8_block + _ue8m0 bitwise.
template <int E>
__device__ __forceinline__ void mxfp8_fake_quant_part(const float (&x)[E], float (&out)[E]) {
  static_assert(E == 4 || E == 8);
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < E; ++i) {
    amax = fmaxf(amax, fabsf(x[i]));
  }
#pragma unroll
  for (int s = 1; s < 32 / E; s <<= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, s));
  }
  const float min_scale = __int_as_float(0x00400000);  // 2^-127
  const float raw = __fmul_rn(amax, static_cast<float>(1.0 / 448.0));
  int exponent = ((__float_as_int(raw) + 0x007FFFFF) & 0x7F800000) >> 23;
  exponent = raw <= min_scale ? 0 : min(exponent, 254);
  if (raw != raw) {
    exponent = 255;
  }
  const float scale = exponent == 255 ? __int_as_float(0x7FC00000) : fmaxf(__int_as_float(exponent << 23), min_scale);
  float inverse = exponent == 0 ? __int_as_float(0x7F000000) : __frcp_rn(scale);
  if (exponent == 255) {
    inverse = 0.0f;
  }
  const float ue8m0 = exponent == 0 ? min_scale : __int_as_float(exponent << 23);
#pragma unroll
  for (int i = 0; i < E; i += 2) {
    float v0 = __fmul_rn(x[i], inverse);
    float v1 = __fmul_rn(x[i + 1], inverse);
    // Propagate NaN like Triton's propagate_nan=ALL.
    v0 = (v0 != v0) ? v0 : fminf(fmaxf(v0, -448.0f), 448.0f);
    v1 = (v1 != v1) ? v1 : fminf(fmaxf(v1, -448.0f), 448.0f);
    float q0, q1;
    e4m3_round_pair(v0, v1, q0, q1);
    out[i] = __fmul_rn(q0, ue8m0);
    out[i + 1] = __fmul_rn(q1, ue8m0);
  }
}

// ============================================================================
// 1. Decode local counting sort + 16-row m_block scheduler (1 CTA, 512 threads)
// ============================================================================

template <int kMaxRounds, bool kUsePDL>
__global__ void __launch_bounds__(kDecodeRouteThreads, 1) marlin_decode_route_kernel(
    const int* __restrict__ ids,
    const float* __restrict__ weights,
    int* __restrict__ local_offsets,
    int* __restrict__ local_dst2src,
    int* __restrict__ local_src2dst,
    int* __restrict__ local_expert,
    float* __restrict__ local_gamma,
    int* __restrict__ m_block_expert,
    int* __restrict__ m_block_row0,
    int* __restrict__ m_block_rows,
    int* __restrict__ num_m_blocks,
    int n,
    int start,
    int num_local) {
  __shared__ alignas(16) uint16_t chunk_counts[kMaxRounds * kDecodeRouteWarps * kMaxLocalExperts];
  __shared__ int local_off[kMaxLocalExperts + 1];
  __shared__ int block_start[kMaxLocalExperts + 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int chunks = (n + 31) >> 5;
  const int stride = ((num_local + 7) >> 3) << 3;

  const int zero_u4 = (chunks * stride) >> 3;
  for (int i = tid; i < zero_u4; i += kDecodeRouteThreads) {
    reinterpret_cast<uint4*>(chunk_counts)[i] = make_uint4(0u, 0u, 0u, 0u);
  }

  device::PDLWaitPrimary<kUsePDL>();
  device::PDLTriggerSecondary<kUsePDL>();

  int exp_r[kMaxRounds];
  int rank_r[kMaxRounds];
  float w_r[kMaxRounds];

#pragma unroll
  for (int r = 0; r < kMaxRounds; ++r) {
    const int p = r * kDecodeRouteThreads + tid;
    if (p < n) {
      const int e = ids[p] - start;
      exp_r[r] = (e >= 0 && e < num_local) ? e : -1;
      w_r[r] = weights[p];
    } else {
      exp_r[r] = -1;
      w_r[r] = 0.0f;
    }
  }
  __syncthreads();

#pragma unroll
  for (int r = 0; r < kMaxRounds; ++r) {
    const int base_p = r * kDecodeRouteThreads;
    if (base_p >= n) break;
    if (base_p + warp * 32 < n) {
      const int key = exp_r[r] >= 0 ? exp_r[r] : 128;
      const unsigned same = same_lanes_8bit(key);
      rank_r[r] = __popc(same & ((1u << lane) - 1u));
      if (exp_r[r] >= 0 && lane == __ffs(same) - 1) {
        chunk_counts[(r * kDecodeRouteWarps + warp) * stride + exp_r[r]] = static_cast<uint16_t>(__popc(same));
      }
    }
  }
  __syncthreads();

  if (tid < num_local) {
    int sum = 0;
    for (int c = 0; c < chunks; ++c) {
      const int cnt = static_cast<int>(chunk_counts[c * stride + tid]);
      chunk_counts[c * stride + tid] = static_cast<uint16_t>(sum);
      sum += cnt;
    }
    local_off[tid] = sum;
    block_start[tid] = (sum + 15) >> 4;
  }
  __syncthreads();

  if (warp == 0) {
    warp0_exclusive_scan_128(local_off, num_local);
    warp0_exclusive_scan_128(block_start, num_local);
  }
  __syncthreads();

  if (tid <= num_local) {
    local_offsets[tid] = local_off[tid];
  }
  const int total_blocks = block_start[num_local];
  if (tid == 0) {
    num_m_blocks[0] = total_blocks;
  }

#pragma unroll
  for (int r = 0; r < kMaxRounds; ++r) {
    const int p = r * kDecodeRouteThreads + tid;
    if (p >= n) break;
    const int e = exp_r[r];
    if (e >= 0) {
      const int chunk = r * kDecodeRouteWarps + warp;
      const int dst = local_off[e] + static_cast<int>(chunk_counts[chunk * stride + e]) + rank_r[r];
      local_dst2src[dst] = p;
      local_src2dst[p] = dst;
      local_expert[dst] = e;
      local_gamma[dst] = w_r[r];
    }
  }

  for (int b = tid; b < total_blocks; b += kDecodeRouteThreads) {
    int lo = 0;
    int hi = num_local;
    while (lo + 1 < hi) {
      const int mid = (lo + hi) >> 1;
      if (block_start[mid] <= b) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    const int chunk = b - block_start[lo];
    const int count = local_off[lo + 1] - local_off[lo];
    m_block_expert[b] = lo;
    m_block_row0[b] = local_off[lo] + chunk * 16;
    m_block_rows[b] = min(16, count - chunk * 16);
  }
}

// ============================================================================
// 2. Prefill local counting sort + coalesced 128-bit gather
// ============================================================================

template <bool kUsePDL>
__global__ void __launch_bounds__(kPrefillThreads) prefill_hist_kernel(
    const int* __restrict__ ids, int* __restrict__ tile_counts, int n, int start, int num_local, int tile_sz) {
  __shared__ int hist[kMaxLocalExperts];
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < num_local) {
    hist[tid] = 0;
  }
  __syncthreads();

  device::PDLWaitPrimary<kUsePDL>();
  device::PDLTriggerSecondary<kUsePDL>();

  const int cta_start = static_cast<int>(blockIdx.x) * tile_sz;
  const int cta_end = min(cta_start + tile_sz, n);
  for (int p = cta_start + tid; p < cta_end; p += kPrefillThreads) {
    const int e = ids[p] - start;
    if (e >= 0 && e < num_local) {
      atomicAdd(&hist[e], 1);
    }
  }
  __syncthreads();

  if (tid < num_local) {
    tile_counts[static_cast<int>(blockIdx.x) * num_local + tid] = hist[tid];
  }
}

template <bool kUsePDL>
__global__ void __launch_bounds__(128) prefill_scan_kernel(
    const int* __restrict__ tile_counts,
    int* __restrict__ tile_offsets,
    int* __restrict__ local_offsets,
    int* __restrict__ local_offs,
    int num_tiles,
    int num_local) {
  __shared__ int expert_off[kMaxLocalExperts + 1];
  const int tid = static_cast<int>(threadIdx.x);

  device::PDLWaitPrimary<kUsePDL>();
  device::PDLTriggerSecondary<kUsePDL>();

  if (tid < num_local) {
    int sum = 0;
    for (int t = 0; t < num_tiles; ++t) {
      const int c = tile_counts[t * num_local + tid];
      tile_offsets[t * num_local + tid] = sum;
      sum += c;
    }
    expert_off[tid] = sum;
  }
  __syncthreads();

  if (tid < 32) {
    warp0_exclusive_scan_128(expert_off, num_local);
  }
  __syncthreads();

  if (tid < num_local) {
    const int base = expert_off[tid];
    local_offsets[tid] = base;
    local_offs[tid] = expert_off[tid + 1];
    for (int t = 0; t < num_tiles; ++t) {
      tile_offsets[t * num_local + tid] += base;
    }
  }
  if (tid == 0) {
    local_offsets[num_local] = expert_off[num_local];
  }
}

template <bool kUsePDL>
__global__ void __launch_bounds__(kPrefillThreads) prefill_scatter_kernel(
    const int* __restrict__ ids,
    const float* __restrict__ weights,
    const int* __restrict__ tile_offsets,
    int* __restrict__ local_dst2src,
    int* __restrict__ local_src2dst,
    int* __restrict__ local_expert,
    float* __restrict__ local_gamma,
    int n,
    int start,
    int num_local,
    int tile_sz) {
  __shared__ int base[kMaxLocalExperts];
  __shared__ int warp_off[kPrefillWarps][kMaxLocalExperts];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  device::PDLWaitPrimary<kUsePDL>();
  device::PDLTriggerSecondary<kUsePDL>();

  if (tid < num_local) {
    base[tid] = tile_offsets[static_cast<int>(blockIdx.x) * num_local + tid];
  }
  __syncthreads();

  const int cta_start = static_cast<int>(blockIdx.x) * tile_sz;
  const int cta_end = min(cta_start + tile_sz, n);

  for (int chunk_p = cta_start; chunk_p < cta_end; chunk_p += kPrefillThreads) {
    if (tid < num_local) {
#pragma unroll
      for (int wp = 0; wp < kPrefillWarps; ++wp) {
        warp_off[wp][tid] = 0;
      }
    }
    __syncthreads();

    const int p = chunk_p + tid;
    int e = -1;
    float w = 0.0f;
    if (p < cta_end) {
      const int raw = ids[p] - start;
      if (raw >= 0 && raw < num_local) {
        e = raw;
        w = weights[p];
      }
    }
    const int key = e >= 0 ? e : 128;
    const unsigned same = same_lanes_8bit(key);
    const int rank = __popc(same & ((1u << lane) - 1u));
    if (e >= 0 && lane == __ffs(same) - 1) {
      warp_off[warp][e] = __popc(same);
    }
    __syncthreads();

    if (tid < num_local) {
      int cur = base[tid];
#pragma unroll
      for (int wp = 0; wp < kPrefillWarps; ++wp) {
        const int cnt = warp_off[wp][tid];
        warp_off[wp][tid] = cur;
        cur += cnt;
      }
      base[tid] = cur;
    }
    __syncthreads();

    if (e >= 0) {
      const int dst = warp_off[warp][e] + rank;
      local_dst2src[dst] = p;
      local_src2dst[p] = dst;
      local_expert[dst] = e;
      local_gamma[dst] = w;
    }
    __syncthreads();
  }
}

template <bool kUsePDL>
__global__ void gather_local_rows_kernel(
    const __nv_bfloat16* __restrict__ xq,
    const int* __restrict__ local_dst2src,
    const int* __restrict__ local_offsets,
    __nv_bfloat16* __restrict__ x_sorted,
    int num_local,
    int top_k,
    int width) {
  device::PDLWaitPrimary<kUsePDL>();
  device::PDLTriggerSecondary<kUsePDL>();

  const int local_rows = local_offsets[num_local];
  const int col = static_cast<int>(threadIdx.x) * 8;
  const bool active = col < width;
  for (int r = static_cast<int>(blockIdx.x); r < local_rows; r += static_cast<int>(gridDim.x)) {
    if (active) {
      const int token = __ldg(local_dst2src + r) / top_k;
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(xq + static_cast<int64_t>(token) * width + col));
      *reinterpret_cast<uint4*>(x_sorted + static_cast<int64_t>(r) * width + col) = v;
    }
  }
}

// ============================================================================
// 3. Single-pass register-resident activation fake-quantize (NVFP4 & MXFP8)
// ============================================================================

template <bool kUsePDL>
__global__ void fake_quantize_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ amax_out,
    int rows,
    int width) {
  __shared__ float red[2][32];

  device::PDLWaitPrimary<kUsePDL>();
  device::PDLTriggerSecondary<kUsePDL>();

  const int tid = static_cast<int>(threadIdx.x);
  const int col = tid * 8;
  const bool active = col < width;
  int parity = 0;

  for (int r = static_cast<int>(blockIdx.x); r < rows; r += static_cast<int>(gridDim.x), parity ^= 1) {
    float v[8] = {};
    if (active) {
      const uint4 raw = __ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(r) * width + col));
      const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        v[i] = __bfloat162float(h[i]);
      }
    }
    float bmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      bmax = fmaxf(bmax, fabsf(v[i]));
    }
    bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 1));
    const float amax = block_max_reduce(bmax, red[parity]);
    float q[8];
    nvfp4_fake_quant_part<8>(v, amax, bmax, q);
    if (active) {
      if (tid == 0) {
        amax_out[r] = amax;
      }
      uint4 out_raw;
      __nv_bfloat16* out_h = reinterpret_cast<__nv_bfloat16*>(&out_raw);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        out_h[i] = __float2bfloat16_rn(q[i]);
      }
      *reinterpret_cast<uint4*>(y + static_cast<int64_t>(r) * width + col) = out_raw;
    }
  }
}

template <bool kUsePDL>
__global__ void
fake_quantize_mxfp8_kernel(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ y, int rows, int width) {
  device::PDLWaitPrimary<kUsePDL>();
  device::PDLTriggerSecondary<kUsePDL>();

  const int col = static_cast<int>(threadIdx.x) * 8;
  const bool active = col < width;

  for (int r = static_cast<int>(blockIdx.x); r < rows; r += static_cast<int>(gridDim.x)) {
    float v[8] = {};
    if (active) {
      const uint4 raw = __ldg(reinterpret_cast<const uint4*>(x + static_cast<int64_t>(r) * width + col));
      const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        v[i] = __bfloat162float(h[i]);
      }
    }
    float q[8];
    mxfp8_fake_quant_part<8>(v, q);
    if (active) {
      uint4 out_raw;
      __nv_bfloat16* out_h = reinterpret_cast<__nv_bfloat16*>(&out_raw);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        out_h[i] = __float2bfloat16_rn(q[i]);
      }
      *reinterpret_cast<uint4*>(y + static_cast<int64_t>(r) * width + col) = out_raw;
    }
  }
}

// ============================================================================
// 4. Single-pass compact SwiGLU + fake-quantize (NVFP4 & MXFP8)
// ============================================================================

template <bool kUsePDL>
__global__ void swiglu_fake_quantize_compact_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ acc,
    const int* __restrict__ local_dst2src,
    const int* __restrict__ local_expert,
    const float* __restrict__ local_gamma,
    const int* __restrict__ local_offsets,
    const float* __restrict__ x_amax,
    const float* __restrict__ w_amax,
    const float* __restrict__ w_denom,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ y_amax,
    int num_local,
    int top_k,
    int width,
    float gate_cap,
    float up_cap) {
  __shared__ float red[2][32];

  device::PDLWaitPrimary<kUsePDL>();
  device::PDLTriggerSecondary<kUsePDL>();

  const int local_rows = local_offsets[num_local];
  const float rcp_denom = __frcp_rn(__fmul_rn(1536.0f, w_denom[0]));
  const int tid = static_cast<int>(threadIdx.x);
  const int col = tid * 4;
  const bool active = col < width;
  int parity = 0;

  for (int r = static_cast<int>(blockIdx.x); r < local_rows; r += static_cast<int>(gridDim.x), parity ^= 1) {
    float v[4] = {};
    if (active) {
      const int src = __ldg(local_dst2src + r);
      const int expert = __ldg(local_expert + r);
      const float scale = __fmul_rn(__fmul_rn(__ldg(x_amax + src / top_k), __ldg(w_amax + expert)), rcp_denom);
      const float gamma = __ldg(local_gamma + r);
      const uint4 raw = __ldg(reinterpret_cast<const uint4*>(acc + static_cast<int64_t>(r) * (2 * width) + 2 * col));
      const __nv_bfloat16* gu = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float gate = round_bf16(__fmul_rn(__bfloat162float(gu[2 * i]), scale));
        const float up = round_bf16(__fmul_rn(__bfloat162float(gu[2 * i + 1]), scale));
        v[i] = round_bf16(capped_swiglu(gate, up, gamma, gate_cap, up_cap));
      }
    }
    float bmax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 1));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, 2));
    const float amax = block_max_reduce(bmax, red[parity]);
    float q[4];
    nvfp4_fake_quant_part<4>(v, amax, bmax, q);
    if (active) {
      if (tid == 0) {
        y_amax[r] = amax;
      }
      uint2 out_raw;
      __nv_bfloat16* out_h = reinterpret_cast<__nv_bfloat16*>(&out_raw);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        out_h[i] = __float2bfloat16_rn(q[i]);
      }
      *reinterpret_cast<uint2*>(y + static_cast<int64_t>(r) * width + col) = out_raw;
    }
  }
}

template <bool kUsePDL>
__global__ void swiglu_fake_quantize_compact_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ acc,
    const float* __restrict__ local_gamma,
    const int* __restrict__ local_offsets,
    __nv_bfloat16* __restrict__ y,
    int num_local,
    int width,
    float gate_cap,
    float up_cap) {
  device::PDLWaitPrimary<kUsePDL>();
  device::PDLTriggerSecondary<kUsePDL>();

  const int local_rows = local_offsets[num_local];
  const int col = static_cast<int>(threadIdx.x) * 4;
  const bool active = col < width;

  for (int r = static_cast<int>(blockIdx.x); r < local_rows; r += static_cast<int>(gridDim.x)) {
    float v[4] = {};
    if (active) {
      const float gamma = __ldg(local_gamma + r);
      const uint4 raw = __ldg(reinterpret_cast<const uint4*>(acc + static_cast<int64_t>(r) * (2 * width) + 2 * col));
      const __nv_bfloat16* gu = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float gate = __bfloat162float(gu[2 * i]);
        const float up = __bfloat162float(gu[2 * i + 1]);
        v[i] = round_bf16(capped_swiglu(gate, up, gamma, gate_cap, up_cap));
      }
    }
    float q[4];
    mxfp8_fake_quant_part<4>(v, q);
    if (active) {
      uint2 out_raw;
      __nv_bfloat16* out_h = reinterpret_cast<__nv_bfloat16*>(&out_raw);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        out_h[i] = __float2bfloat16_rn(q[i]);
      }
      *reinterpret_cast<uint2*>(y + static_cast<int64_t>(r) * width + col) = out_raw;
    }
  }
}

// ============================================================================
// 5. Exact top-k order FP32 reduction from compact sorted rows
// ============================================================================

template <bool kNvfp4, typename OutT, bool kUsePDL>
__global__ void sorted_partial_kernel(
    const __nv_bfloat16* __restrict__ down,
    const int* __restrict__ ids,
    const int* __restrict__ local_src2dst,
    const float* __restrict__ y_amax,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom,
    OutT* __restrict__ out,
    int tokens,
    int start,
    int num_local,
    int top_k,
    int width) {
  __shared__ int s_row[2][kMaxTopK];
  __shared__ float s_scale[2][kMaxTopK];

  device::PDLWaitPrimary<kUsePDL>();
  device::PDLTriggerSecondary<kUsePDL>();

  float rcp_denom = 1.0f;
  if constexpr (kNvfp4) {
    rcp_denom = __frcp_rn(__fmul_rn(1536.0f, w2_denom[0]));
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int col = tid * 8;
  const bool active = col < width;
  int parity = 0;

  for (int token = static_cast<int>(blockIdx.x); token < tokens; token += static_cast<int>(gridDim.x), parity ^= 1) {
    if (tid < top_k) {
      const int src = token * top_k + tid;
      const int expert = __ldg(ids + src) - start;
      if (expert >= 0 && expert < num_local) {
        const int lr = __ldg(local_src2dst + src);
        s_row[parity][tid] = lr;
        if constexpr (kNvfp4) {
          s_scale[parity][tid] = __fmul_rn(__fmul_rn(__ldg(y_amax + lr), __ldg(w2_amax + expert)), rcp_denom);
        }
      } else {
        s_row[parity][tid] = -1;
      }
    }
    __syncthreads();

    if (active) {
      float total[8] = {};
      for (int k = 0; k < top_k; ++k) {
        const int lr = s_row[parity][k];
        if (lr >= 0) {
          const uint4 raw = __ldg(reinterpret_cast<const uint4*>(down + static_cast<int64_t>(lr) * width + col));
          const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&raw);
          if constexpr (kNvfp4) {
            const float sc = s_scale[parity][k];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              total[i] = __fadd_rn(total[i], round_bf16(__fmul_rn(__bfloat162float(h[i]), sc)));
            }
          } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              total[i] = __fadd_rn(total[i], __bfloat162float(h[i]));
            }
          }
        }
      }
      if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
        uint4 out_raw;
        __nv_bfloat16* out_h = reinterpret_cast<__nv_bfloat16*>(&out_raw);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          out_h[i] = __float2bfloat16_rn(total[i]);
        }
        *reinterpret_cast<uint4*>(out + static_cast<int64_t>(token) * width + col) = out_raw;
      } else {
        float4 f0 = make_float4(total[0], total[1], total[2], total[3]);
        float4 f1 = make_float4(total[4], total[5], total[6], total[7]);
        float4* dst = reinterpret_cast<float4*>(out + static_cast<int64_t>(token) * width + col);
        dst[0] = f0;
        dst[1] = f1;
      }
    }
  }
}

// ============================================================================
// TVM-FFI host entrypoints
// ============================================================================

template <bool kUsePDL>
void decode_route(
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView weights,
    tvm::ffi::TensorView local_offsets,
    tvm::ffi::TensorView local_dst2src,
    tvm::ffi::TensorView local_src2dst,
    tvm::ffi::TensorView local_expert,
    tvm::ffi::TensorView local_gamma,
    tvm::ffi::TensorView m_block_expert,
    tvm::ffi::TensorView m_block_row0,
    tvm::ffi::TensorView m_block_rows,
    tvm::ffi::TensorView num_m_blocks,
    int32_t start,
    int32_t num_local) {
  using namespace host;
  CHECK_HOST(start >= 0) << start;
  CHECK_HOST(num_local > 0 && num_local <= kMaxLocalExperts) << num_local;

  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  auto N = SymbolicSize{"n"};
  TensorMatcher({N}).with_dtype<int32_t>().with_device(device).verify(ids);
  TensorMatcher({N}).with_dtype<float>().with_device(device).verify(weights);
  TensorMatcher({num_local + 1}).with_dtype<int32_t>().with_device(device).verify(local_offsets);
  TensorMatcher({N}).with_dtype<int32_t>().with_device(device).verify(local_dst2src);
  TensorMatcher({N}).with_dtype<int32_t>().with_device(device).verify(local_src2dst);
  TensorMatcher({N}).with_dtype<int32_t>().with_device(device).verify(local_expert);
  TensorMatcher({N}).with_dtype<float>().with_device(device).verify(local_gamma);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(m_block_expert);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(m_block_row0);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(m_block_rows);
  TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(num_m_blocks);

  const auto n = static_cast<int>(N.unwrap());
  CHECK_HOST(n > 0 && n <= kMaxDecodeIds) << n;
  const auto max_m_blocks = n <= num_local ? n : num_local + (n - num_local) / 16;
  CHECK_HOST(
      m_block_expert.size(0) >= max_m_blocks && m_block_row0.size(0) >= max_m_blocks &&
      m_block_rows.size(0) >= max_m_blocks)
      << max_m_blocks;

  auto launch = [&](auto kernel) {
    LaunchKernel(1, kDecodeRouteThreads, ids.device())
        .config({.use_pdl = kUsePDL})(
            kernel,
            static_cast<const int*>(ids.data_ptr()),
            static_cast<const float*>(weights.data_ptr()),
            static_cast<int*>(local_offsets.data_ptr()),
            static_cast<int*>(local_dst2src.data_ptr()),
            static_cast<int*>(local_src2dst.data_ptr()),
            static_cast<int*>(local_expert.data_ptr()),
            static_cast<float*>(local_gamma.data_ptr()),
            static_cast<int*>(m_block_expert.data_ptr()),
            static_cast<int*>(m_block_row0.data_ptr()),
            static_cast<int*>(m_block_rows.data_ptr()),
            static_cast<int*>(num_m_blocks.data_ptr()),
            n,
            start,
            num_local);
  };

  if (n <= kDecodeRouteThreads) {
    launch(marlin_decode_route_kernel<1, kUsePDL>);
  } else if (n <= 4 * kDecodeRouteThreads) {
    launch(marlin_decode_route_kernel<4, kUsePDL>);
  } else {
    launch(marlin_decode_route_kernel<8, kUsePDL>);
  }
}

template <bool kUsePDL>
void prefill_route_gather(
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView weights,
    tvm::ffi::TensorView xq,
    tvm::ffi::TensorView tile_counts,
    tvm::ffi::TensorView tile_offsets,
    tvm::ffi::TensorView local_offsets,
    tvm::ffi::TensorView local_offs,
    tvm::ffi::TensorView local_dst2src,
    tvm::ffi::TensorView local_src2dst,
    tvm::ffi::TensorView local_expert,
    tvm::ffi::TensorView local_gamma,
    tvm::ffi::TensorView x_sorted,
    int32_t start,
    int32_t num_local,
    int32_t top_k) {
  using namespace host;
  CHECK_HOST(start >= 0) << start;
  CHECK_HOST(num_local > 0 && num_local <= kMaxLocalExperts) << num_local;
  CHECK_HOST(top_k > 0) << top_k;

  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  auto N = SymbolicSize{"n"};
  auto W = SymbolicSize{"width"};
  TensorMatcher({N}).with_dtype<int32_t>().with_device(device).verify(ids);
  TensorMatcher({N}).with_dtype<float>().with_device(device).verify(weights);
  TensorMatcher({-1, W}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(xq);
  TensorMatcher({N, W}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(x_sorted);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(tile_counts);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(tile_offsets);
  TensorMatcher({num_local + 1}).with_dtype<int32_t>().with_device(device).verify(local_offsets);
  TensorMatcher({num_local}).with_dtype<int32_t>().with_device(device).verify(local_offs);
  TensorMatcher({N}).with_dtype<int32_t>().with_device(device).verify(local_dst2src);
  TensorMatcher({N}).with_dtype<int32_t>().with_device(device).verify(local_src2dst);
  TensorMatcher({N}).with_dtype<int32_t>().with_device(device).verify(local_expert);
  TensorMatcher({N}).with_dtype<float>().with_device(device).verify(local_gamma);

  const auto n = static_cast<int>(N.unwrap());
  const auto width = static_cast<int>(W.unwrap());
  CHECK_HOST(n > 0) << n;
  CHECK_HOST(width > 0 && width <= 8192 && width % 8 == 0) << width;
  CHECK_HOST(xq.size(0) * top_k >= n) << xq.size(0) << ' ' << top_k << ' ' << n;

  const auto tile_sz = (n + kPrefillTiles - 1) / kPrefillTiles;
  const auto num_tiles = (n + tile_sz - 1) / tile_sz;
  const auto scratch_needed = static_cast<int64_t>(num_tiles) * num_local;
  CHECK_HOST(tile_counts.numel() >= scratch_needed && tile_offsets.numel() >= scratch_needed) << scratch_needed;

  LaunchKernel(static_cast<unsigned>(num_tiles), kPrefillThreads, ids.device())
      .config({.use_pdl = kUsePDL})(
          prefill_hist_kernel<kUsePDL>,
          static_cast<const int*>(ids.data_ptr()),
          static_cast<int*>(tile_counts.data_ptr()),
          n,
          start,
          num_local,
          tile_sz);

  LaunchKernel(1, 128, ids.device())
      .config({.use_pdl = kUsePDL})(
          prefill_scan_kernel<kUsePDL>,
          static_cast<const int*>(tile_counts.data_ptr()),
          static_cast<int*>(tile_offsets.data_ptr()),
          static_cast<int*>(local_offsets.data_ptr()),
          static_cast<int*>(local_offs.data_ptr()),
          num_tiles,
          num_local);

  LaunchKernel(static_cast<unsigned>(num_tiles), kPrefillThreads, ids.device())
      .config({.use_pdl = kUsePDL})(
          prefill_scatter_kernel<kUsePDL>,
          static_cast<const int*>(ids.data_ptr()),
          static_cast<const float*>(weights.data_ptr()),
          static_cast<const int*>(tile_offsets.data_ptr()),
          static_cast<int*>(local_dst2src.data_ptr()),
          static_cast<int*>(local_src2dst.data_ptr()),
          static_cast<int*>(local_expert.data_ptr()),
          static_cast<float*>(local_gamma.data_ptr()),
          n,
          start,
          num_local,
          tile_sz);

  const auto gather_threads = ((width / 8 + 31) / 32) * 32;
  const auto sm_cap = 6 * static_cast<int64_t>(runtime::get_sm_count(ids.device().device_id));
  const auto gather_grid = static_cast<unsigned>(std::min<int64_t>(n, sm_cap));
  LaunchKernel(gather_grid, static_cast<unsigned>(gather_threads), ids.device())
      .config({.use_pdl = kUsePDL})(
          gather_local_rows_kernel<kUsePDL>,
          static_cast<const __nv_bfloat16*>(xq.data_ptr()),
          static_cast<const int*>(local_dst2src.data_ptr()),
          static_cast<const int*>(local_offsets.data_ptr()),
          static_cast<__nv_bfloat16*>(x_sorted.data_ptr()),
          num_local,
          top_k,
          width);
}

template <bool kUsePDL>
void fake_quantize_nvfp4(tvm::ffi::TensorView x, tvm::ffi::TensorView y, tvm::ffi::TensorView amax) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  auto M = SymbolicSize{"rows"};
  auto W = SymbolicSize{"width"};
  TensorMatcher({M, W}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(x);
  TensorMatcher({M, W}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(y);
  TensorMatcher({M}).with_dtype<float>().with_device(device).verify(amax);

  const auto rows = static_cast<int>(M.unwrap());
  const auto width = static_cast<int>(W.unwrap());
  CHECK_HOST(width > 0 && width <= 8192 && width % 16 == 0) << width;
  if (rows == 0) return;

  const auto threads = ((width / 8 + 31) / 32) * 32;
  const auto sm_cap = 4 * static_cast<int64_t>(runtime::get_sm_count(x.device().device_id));
  const auto grid = static_cast<unsigned>(std::min<int64_t>(rows, sm_cap));
  LaunchKernel(grid, static_cast<unsigned>(threads), x.device())
      .config({.use_pdl = kUsePDL})(
          fake_quantize_nvfp4_kernel<kUsePDL>,
          static_cast<const __nv_bfloat16*>(x.data_ptr()),
          static_cast<__nv_bfloat16*>(y.data_ptr()),
          static_cast<float*>(amax.data_ptr()),
          rows,
          width);
}

template <bool kUsePDL>
void fake_quantize_mxfp8(tvm::ffi::TensorView x, tvm::ffi::TensorView y) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  auto M = SymbolicSize{"rows"};
  auto W = SymbolicSize{"width"};
  TensorMatcher({M, W}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(x);
  TensorMatcher({M, W}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(y);

  const auto rows = static_cast<int>(M.unwrap());
  const auto width = static_cast<int>(W.unwrap());
  CHECK_HOST(width > 0 && width <= 8192 && width % 32 == 0) << width;
  if (rows == 0) return;

  const auto threads = ((width / 8 + 31) / 32) * 32;
  const auto sm_cap = 4 * static_cast<int64_t>(runtime::get_sm_count(x.device().device_id));
  const auto grid = static_cast<unsigned>(std::min<int64_t>(rows, sm_cap));
  LaunchKernel(grid, static_cast<unsigned>(threads), x.device())
      .config({.use_pdl = kUsePDL})(
          fake_quantize_mxfp8_kernel<kUsePDL>,
          static_cast<const __nv_bfloat16*>(x.data_ptr()),
          static_cast<__nv_bfloat16*>(y.data_ptr()),
          rows,
          width);
}

template <bool kUsePDL>
void swiglu_fake_quantize_compact_nvfp4(
    tvm::ffi::TensorView acc,
    tvm::ffi::TensorView local_dst2src,
    tvm::ffi::TensorView local_expert,
    tvm::ffi::TensorView local_gamma,
    tvm::ffi::TensorView local_offsets,
    tvm::ffi::TensorView x_amax,
    tvm::ffi::TensorView w_amax,
    tvm::ffi::TensorView w_denom,
    tvm::ffi::TensorView y,
    tvm::ffi::TensorView y_amax,
    int32_t num_local,
    int32_t top_k,
    float gate_cap,
    float up_cap) {
  using namespace host;
  CHECK_HOST(num_local > 0 && num_local <= kMaxLocalExperts) << num_local;
  CHECK_HOST(top_k > 0) << top_k;

  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  auto M = SymbolicSize{"rows"};
  TensorMatcher({M, -1}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(acc);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(local_dst2src);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(local_expert);
  TensorMatcher({-1}).with_dtype<float>().with_device(device).verify(local_gamma);
  TensorMatcher({num_local + 1}).with_dtype<int32_t>().with_device(device).verify(local_offsets);
  TensorMatcher({-1}).with_dtype<float>().with_device(device).verify(x_amax);
  TensorMatcher({-1}).with_dtype<float>().with_device(device).verify(w_amax);
  TensorMatcher({1}).with_dtype<float>().with_device(device).verify(w_denom);
  TensorMatcher({M, -1}).with_dtype<bf16_t>().with_device(device).ensure_alignment(8).verify(y);
  TensorMatcher({M}).with_dtype<float>().with_device(device).verify(y_amax);

  const auto rows = static_cast<int>(M.unwrap());
  const auto width = static_cast<int>(y.size(1));
  CHECK_HOST(width > 0 && width <= 4096 && width % 16 == 0) << width;
  CHECK_HOST(acc.size(1) == 2 * width) << acc.size(1) << ' ' << width;
  CHECK_HOST(
      local_dst2src.size(0) >= rows && local_expert.size(0) >= rows && local_gamma.size(0) >= rows &&
      w_amax.size(0) >= num_local && x_amax.size(0) * top_k >= rows)
      << rows << ' ' << num_local;
  if (rows == 0) return;

  const auto threads = ((width / 4 + 31) / 32) * 32;
  const auto sm_cap = 4 * static_cast<int64_t>(runtime::get_sm_count(acc.device().device_id));
  const auto grid = static_cast<unsigned>(std::min<int64_t>(rows, sm_cap));
  LaunchKernel(grid, static_cast<unsigned>(threads), acc.device())
      .config({.use_pdl = kUsePDL})(
          swiglu_fake_quantize_compact_nvfp4_kernel<kUsePDL>,
          static_cast<const __nv_bfloat16*>(acc.data_ptr()),
          static_cast<const int*>(local_dst2src.data_ptr()),
          static_cast<const int*>(local_expert.data_ptr()),
          static_cast<const float*>(local_gamma.data_ptr()),
          static_cast<const int*>(local_offsets.data_ptr()),
          static_cast<const float*>(x_amax.data_ptr()),
          static_cast<const float*>(w_amax.data_ptr()),
          static_cast<const float*>(w_denom.data_ptr()),
          static_cast<__nv_bfloat16*>(y.data_ptr()),
          static_cast<float*>(y_amax.data_ptr()),
          num_local,
          top_k,
          width,
          gate_cap,
          up_cap);
}

template <bool kUsePDL>
void swiglu_fake_quantize_compact_mxfp8(
    tvm::ffi::TensorView acc,
    tvm::ffi::TensorView local_gamma,
    tvm::ffi::TensorView local_offsets,
    tvm::ffi::TensorView y,
    int32_t num_local,
    float gate_cap,
    float up_cap) {
  using namespace host;
  CHECK_HOST(num_local > 0 && num_local <= kMaxLocalExperts) << num_local;

  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  auto M = SymbolicSize{"rows"};
  TensorMatcher({M, -1}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(acc);
  TensorMatcher({-1}).with_dtype<float>().with_device(device).verify(local_gamma);
  TensorMatcher({num_local + 1}).with_dtype<int32_t>().with_device(device).verify(local_offsets);
  TensorMatcher({M, -1}).with_dtype<bf16_t>().with_device(device).ensure_alignment(8).verify(y);

  const auto rows = static_cast<int>(M.unwrap());
  const auto width = static_cast<int>(y.size(1));
  CHECK_HOST(width > 0 && width <= 4096 && width % 32 == 0) << width;
  CHECK_HOST(acc.size(1) == 2 * width) << acc.size(1) << ' ' << width;
  CHECK_HOST(local_gamma.size(0) >= rows) << local_gamma.size(0) << ' ' << rows;
  if (rows == 0) return;

  const auto threads = ((width / 4 + 31) / 32) * 32;
  const auto sm_cap = 4 * static_cast<int64_t>(runtime::get_sm_count(acc.device().device_id));
  const auto grid = static_cast<unsigned>(std::min<int64_t>(rows, sm_cap));
  LaunchKernel(grid, static_cast<unsigned>(threads), acc.device())
      .config({.use_pdl = kUsePDL})(
          swiglu_fake_quantize_compact_mxfp8_kernel<kUsePDL>,
          static_cast<const __nv_bfloat16*>(acc.data_ptr()),
          static_cast<const float*>(local_gamma.data_ptr()),
          static_cast<const int*>(local_offsets.data_ptr()),
          static_cast<__nv_bfloat16*>(y.data_ptr()),
          num_local,
          width,
          gate_cap,
          up_cap);
}

template <bool kNvfp4, bool kOutBf16, bool kUsePDL>
void sorted_partial(
    tvm::ffi::TensorView down,
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView local_src2dst,
    tvm::ffi::Optional<tvm::ffi::TensorView> y_amax,
    tvm::ffi::Optional<tvm::ffi::TensorView> w2_amax,
    tvm::ffi::Optional<tvm::ffi::TensorView> w2_denom,
    tvm::ffi::TensorView out,
    int32_t start,
    int32_t num_local,
    int32_t top_k) {
  using namespace host;
  using OutT = std::conditional_t<kOutBf16, bf16_t, float>;
  CHECK_HOST(start >= 0) << start;
  CHECK_HOST(num_local > 0) << num_local;
  CHECK_HOST(top_k > 0 && top_k <= kMaxTopK) << top_k;

  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  auto W = SymbolicSize{"width"};
  TensorMatcher({-1, W}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(down);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(ids);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(local_src2dst);
  TensorMatcher({-1, W}).with_dtype<OutT>().with_device(device).ensure_alignment(16).verify(out);

  const auto tokens = static_cast<int>(out.size(0));
  const auto width = static_cast<int>(W.unwrap());
  const auto down_rows = down.size(0);
  CHECK_HOST(width > 0 && width <= 8192 && width % 8 == 0) << width;
  const auto total_routes = static_cast<int64_t>(tokens) * top_k;
  CHECK_HOST(ids.size(0) == total_routes && local_src2dst.size(0) >= total_routes) << total_routes;

  const float* y_amax_ptr = nullptr;
  const float* w2_amax_ptr = nullptr;
  const float* w2_denom_ptr = nullptr;
  if constexpr (kNvfp4) {
    CHECK_HOST(y_amax.has_value() && w2_amax.has_value() && w2_denom.has_value());
    const auto y_amax_v = y_amax.value();
    const auto w2_amax_v = w2_amax.value();
    const auto w2_denom_v = w2_denom.value();
    TensorMatcher({-1}).with_dtype<float>().with_device(device).verify(y_amax_v);
    TensorMatcher({-1}).with_dtype<float>().with_device(device).verify(w2_amax_v);
    TensorMatcher({1}).with_dtype<float>().with_device(device).verify(w2_denom_v);
    CHECK_HOST(y_amax_v.size(0) >= down_rows && w2_amax_v.size(0) >= num_local) << down_rows << ' ' << num_local;
    y_amax_ptr = static_cast<const float*>(y_amax_v.data_ptr());
    w2_amax_ptr = static_cast<const float*>(w2_amax_v.data_ptr());
    w2_denom_ptr = static_cast<const float*>(w2_denom_v.data_ptr());
  }

  if (tokens == 0) return;

  const auto threads = ((width / 8 + 31) / 32) * 32;
  const auto sm_cap = 6 * static_cast<int64_t>(runtime::get_sm_count(down.device().device_id));
  const auto grid = static_cast<unsigned>(std::min<int64_t>(tokens, sm_cap));
  LaunchKernel(grid, static_cast<unsigned>(threads), down.device())
      .config({.use_pdl = kUsePDL})(
          sorted_partial_kernel<kNvfp4, OutT, kUsePDL>,
          static_cast<const __nv_bfloat16*>(down.data_ptr()),
          static_cast<const int*>(ids.data_ptr()),
          static_cast<const int*>(local_src2dst.data_ptr()),
          y_amax_ptr,
          w2_amax_ptr,
          w2_denom_ptr,
          static_cast<OutT*>(out.data_ptr()),
          tokens,
          start,
          num_local,
          top_k,
          width);
}

}  // namespace sglang::marlin_moe_ops_sm90
