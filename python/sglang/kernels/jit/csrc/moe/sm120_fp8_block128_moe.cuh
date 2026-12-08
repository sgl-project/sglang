#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/activation.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cuda_fp8.h>
#include <limits>
#include <type_traits>

namespace sglang {

// Small-M (1 <= M <= 16) W8A16 GEMV for 128x128 block-scaled FP8 MoE on SM12x:
//   act[t, slot] = silu(x[t] @ dequant(w1_gate[e], w1s_gate[e])^T)
//                * (x[t] @ dequant(w1_up[e], w1s_up[e])^T)
//   out[t] = routed_scaling_factor * sum_slot (topk_weights[t, slot]
//            * (act[t, slot] @ dequant(w2[e], w2s[e])^T))
//
// Two specialized paths minimize both launch overhead and redundant DRAM weight traffic:
//   - M == 1 (Path A): 2 direct kernels (fused w13+SwiGLU, fused w2+weighted sum) with zero
//     routing metadata overhead and a flattened (slot, kb) warp loop for 100% lane utilization
//     even at TP-sharded I = 128, 256.
//   - 2 <= M <= 16 (Path B): 1-CTA bitonic-sort route compaction followed by K-slabbed
//     expert-grouped w13+SwiGLU and sub-warp-partitioned w2 kernels (up to 8 routes/chunk in
//     <= 16 KB dynamic SMEM for any H/I, unpacking each FP8 weight vector once per chunk) plus
//     deterministic BF16 combine.

constexpr uint32_t kFp8BlockSize = 128;
constexpr uint32_t kMaxM = 16;
constexpr uint32_t kMaxTopK = 16;
constexpr uint32_t kMaxRoutes = 256;
constexpr uint32_t kMaxChunkM = 8;
// 48 KB default CUDA limit minus 1024 B compiler-reserved static SMEM (SHARED:1024).
constexpr size_t kMaxDynamicSmemBytes = 47 * 1024;

// Coherent, non-.nc global loads for producer-written buffers (x, topk_ids, topk_weights, meta,
// act, partial). Plain const __restrict__ / __ldg loads lower to ld.global.nc, which ptxas treats
// as kernel-invariant and may hoist above griddepcontrol.wait under PDL.
__device__ __forceinline__ uint4 load_gmem_u4(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

__device__ __forceinline__ int32_t load_gmem_i32(const int32_t* ptr) {
  int32_t v;
  asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ int64_t load_gmem_i64(const int64_t* ptr) {
  int64_t v;
  asm volatile("ld.global.s64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ float load_gmem_f32(const float* ptr) {
  float v;
  asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ bf16_t load_gmem_bf16(const bf16_t* ptr) {
  uint16_t raw;
  asm volatile("ld.global.u16 %0, [%1];" : "=h"(raw) : "l"(ptr) : "memory");
  bf16_t out;
  __builtin_memcpy(&out, &raw, sizeof(out));
  return out;
}

template <typename IdT>
__device__ __forceinline__ int64_t load_gmem_id(const IdT* ptr) {
  if constexpr (sizeof(IdT) == 8) {
    return load_gmem_i64(reinterpret_cast<const int64_t*>(ptr));
  } else {
    return static_cast<int64_t>(load_gmem_i32(reinterpret_cast<const int32_t*>(ptr)));
  }
}

// Streaming weight load for static read-only FP8 expert weights (empirically fastest on SM120
// DRAM-cold sweeps: bypasses L1 pollution while prefetching full 256B L2 sectors).
__device__ __forceinline__ uint4 load_w128(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ void load_bf16x16_to_fp32x2(const bf16_t* xm, float2 (&xf)[8]) {
  using namespace device;
  const uint4 v0 = *reinterpret_cast<const uint4*>(xm);
  const uint4 v1 = *reinterpret_cast<const uint4*>(xm + 8);
  bf16x2_t b0[4];
  bf16x2_t b1[4];
  __builtin_memcpy(b0, &v0, sizeof(v0));
  __builtin_memcpy(b1, &v1, sizeof(v1));
#pragma unroll
  for (uint32_t i = 0; i < 4; ++i) {
    xf[i] = cast<fp32x2_t>(b0[i]);
    xf[4 + i] = cast<fp32x2_t>(b1[i]);
  }
}

__device__ __forceinline__ void unpack_fp8x16_to_fp32x2(const uint4 wv, float2 (&wf)[8]) {
  __nv_fp8x2_e4m3 w2[8];
  __builtin_memcpy(w2, &wv, sizeof(wv));
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    wf[i] = static_cast<float2>(w2[i]);
  }
}

__device__ __forceinline__ float dot16_fp8_u4(const uint4 wv, const float2 (&xf)[8]) {
  __nv_fp8x2_e4m3 w2[8];
  __builtin_memcpy(w2, &wv, sizeof(wv));
  float p0 = 0.0f;
  float p1 = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < 8; ++i) {
    const float2 wf = static_cast<float2>(w2[i]);
    p0 = fmaf(wf.x, xf[i].x, p0);
    p1 = fmaf(wf.y, xf[i].y, p1);
  }
  return p0 + p1;
}

// Dot product of an already-unpacked FP32x16 weight vector with a BF16x16 vector in SMEM.
// Keeps live activation registers to 4 floats so grouped kernels reuse wf[8] across up to
// 8 tokens with zero redundant FP8->FP32 unpack instructions and zero register spills.
__device__ __forceinline__ float dot16_f2_smem(const float2 (&wf)[8], const bf16_t* xm) {
  using namespace device;
  const uint4 v0 = *reinterpret_cast<const uint4*>(xm);
  const uint4 v1 = *reinterpret_cast<const uint4*>(xm + 8);
  bf16x2_t b0[4];
  bf16x2_t b1[4];
  __builtin_memcpy(b0, &v0, sizeof(v0));
  __builtin_memcpy(b1, &v1, sizeof(v1));
  float p0 = 0.0f;
  float p1 = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < 4; ++i) {
    const float2 x0 = cast<fp32x2_t>(b0[i]);
    p0 = fmaf(wf[i].x, x0.x, p0);
    p1 = fmaf(wf[i].y, x0.y, p1);
    const float2 x1 = cast<fp32x2_t>(b1[i]);
    p0 = fmaf(wf[4 + i].x, x1.x, p0);
    p1 = fmaf(wf[4 + i].y, x1.y, p1);
  }
  return p0 + p1;
}

// ---------------------------------------------------------------------------
// Path A (M == 1): Direct 2-kernel pipeline (zero compaction metadata)
// ---------------------------------------------------------------------------

template <uint32_t kRowWarps, uint32_t kRows, bool kUsePDL, typename IdT>
__global__ void __launch_bounds__(kRowWarps * 32) sm120_fp8_block128_moe_w13_swiglu_m1_kernel(
    bf16_t* __restrict__ act,
    const bf16_t* __restrict__ x,
    const uint8_t* __restrict__ w1,
    const float* __restrict__ w1s,
    const IdT* __restrict__ topk_ids,
    const uint32_t E,
    const uint32_t I,
    const uint32_t H,
    const uint32_t K_top) {
  using namespace device;
  constexpr uint32_t kRowsPerBlock = kRowWarps * kRows;
  static_assert(128 % kRowsPerBlock == 0, "kRowWarps * kRows must divide 128");
  constexpr uint32_t kThreads = kRowWarps * 32;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31;
  const uint32_t route = blockIdx.x % K_top;
  const uint32_t n_tile = blockIdx.x / K_top;
  const uint32_t row0 = (n_tile * kRowWarps + warp) * kRows;

  // Wait for primary grid BEFORE reading topk_ids or x (moe_fused_gate triggers PDL early).
  PDLWaitPrimary<kUsePDL>();

  const int64_t expert_raw = load_gmem_id(topk_ids + route);
  if (expert_raw < 0 || static_cast<uint64_t>(expert_raw) >= static_cast<uint64_t>(E)) {
    if (lane == 0) {
#pragma unroll
      for (uint32_t r = 0; r < kRows; ++r) {
        if (row0 + r < I) {
          act[static_cast<size_t>(route) * I + (row0 + r)] = cast<bf16_t>(0.0f);
        }
      }
    }
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  extern __shared__ __align__(16) uint8_t smem_raw[];
  bf16_t* sx = reinterpret_cast<bf16_t*>(smem_raw);
  const uint4* x_vec = reinterpret_cast<const uint4*>(x);
  uint4* sx_vec = reinterpret_cast<uint4*>(sx);
  const uint32_t total_vec = H >> 3;
  for (uint32_t i = tid; i < total_vec; i += kThreads) {
    sx_vec[i] = load_gmem_u4(x_vec + i);
  }
  __syncthreads();

  const uint32_t e = static_cast<uint32_t>(expert_raw);
  const uint32_t grp = lane >> 3;
  const uint32_t sub = lane & 7;
  const uint32_t nkb = H >> 7;
  const uint32_t nb_full = (2 * I) >> 7;

  const size_t expert_w_off = static_cast<size_t>(e) * (static_cast<size_t>(2) * I) * H;
  const size_t expert_ws_off = static_cast<size_t>(e) * nb_full * nkb;
  const uint8_t* wg_base = w1 + expert_w_off + static_cast<size_t>(row0) * H + (sub << 4);
  const uint8_t* wu_base = w1 + expert_w_off + static_cast<size_t>(row0 + I) * H + (sub << 4);
  const float* wsg_row = w1s + expert_ws_off + static_cast<size_t>(row0 >> 7) * nkb;
  const float* wsu_row = w1s + expert_ws_off + static_cast<size_t>((row0 + I) >> 7) * nkb;

  float acc_g[kRows];
  float acc_u[kRows];
#pragma unroll
  for (uint32_t r = 0; r < kRows; ++r) {
    acc_g[r] = 0.0f;
    acc_u[r] = 0.0f;
  }

  for (uint32_t kb = grp; kb < nkb; kb += 4) {
    const uint32_t k_off = kb << 7;
    float2 xf[8];
    load_bf16x16_to_fp32x2(sx + k_off + (sub << 4), xf);

    // Since kRows divides 128 and I % 128 == 0, all rows in [row0, row0 + kRows) share one scale.
    const float sc_g = __ldg(wsg_row + kb);
    const float sc_u = __ldg(wsu_row + kb);
#pragma unroll
    for (uint32_t r = 0; r < kRows; ++r) {
      const uint4 wv_g = load_w128(wg_base + static_cast<size_t>(r) * H + k_off);
      const uint4 wv_u = load_w128(wu_base + static_cast<size_t>(r) * H + k_off);
      acc_g[r] = fmaf(dot16_fp8_u4(wv_g, xf), sc_g, acc_g[r]);
      acc_u[r] = fmaf(dot16_fp8_u4(wv_u, xf), sc_u, acc_u[r]);
    }
  }

#pragma unroll
  for (uint32_t r = 0; r < kRows; ++r) {
    float g = acc_g[r];
    float u = acc_u[r];
#pragma unroll
    for (uint32_t off = 16; off > 0; off >>= 1) {
      g += __shfl_down_sync(0xffffffff, g, off);
      u += __shfl_down_sync(0xffffffff, u, off);
    }
    if (lane == 0 && row0 + r < I) {
      act[static_cast<size_t>(route) * I + (row0 + r)] = cast<bf16_t>(device::activation::silu<false>(g) * u);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <uint32_t kRowWarps, uint32_t kRows, bool kUsePDL, typename IdT>
__global__ void __launch_bounds__(kRowWarps * 32) sm120_fp8_block128_moe_w2_sum_m1_kernel(
    bf16_t* __restrict__ out,
    const bf16_t* __restrict__ act,
    const uint8_t* __restrict__ w2,
    const float* __restrict__ w2s,
    const IdT* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint32_t E,
    const uint32_t H,
    const uint32_t I,
    const uint32_t K_top,
    const float routed_scaling_factor) {
  using namespace device;
  constexpr uint32_t kRowsPerBlock = kRowWarps * kRows;
  static_assert(128 % kRowsPerBlock == 0, "kRowWarps * kRows must divide 128");
  constexpr uint32_t kThreads = kRowWarps * 32;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31;
  const uint32_t grp = lane >> 3;
  const uint32_t sub = lane & 7;
  const uint32_t row0 = (blockIdx.x * kRowWarps + warp) * kRows;
  const uint32_t nkb = I >> 7;
  const uint32_t nb_h = H >> 7;

  extern __shared__ __align__(16) uint8_t smem_raw[];
  bf16_t* s_act = reinterpret_cast<bf16_t*>(smem_raw);
  const size_t s_act_bytes = (static_cast<size_t>(K_top) * I * sizeof(bf16_t) + 15) & ~size_t(15);
  int32_t* s_ids = reinterpret_cast<int32_t*>(smem_raw + s_act_bytes);
  const size_t s_ids_bytes = (static_cast<size_t>(K_top) * sizeof(int32_t) + 15) & ~size_t(15);
  float* s_wts = reinterpret_cast<float*>(smem_raw + s_act_bytes + s_ids_bytes);

  // Wait for Kernel 1 to retire ALL reads of hidden_states & writes of act (safe for inplace=True).
  PDLWaitPrimary<kUsePDL>();

  const uint4* act_vec = reinterpret_cast<const uint4*>(act);
  uint4* s_act_vec = reinterpret_cast<uint4*>(s_act);
  const uint32_t total_vec = (K_top * I) >> 3;
  for (uint32_t i = tid; i < total_vec; i += kThreads) {
    s_act_vec[i] = load_gmem_u4(act_vec + i);
  }
  if (tid < K_top) {
    const int64_t raw = load_gmem_id(topk_ids + tid);
    s_ids[tid] = (raw >= 0 && static_cast<uint64_t>(raw) < static_cast<uint64_t>(E)) ? static_cast<int32_t>(raw) : -1;
    s_wts[tid] = load_gmem_f32(topk_weights + tid);
  }
  __syncthreads();

  float acc[kRows];
#pragma unroll
  for (uint32_t r = 0; r < kRows; ++r) {
    acc[r] = 0.0f;
  }

  const size_t expert_w2_stride = static_cast<size_t>(H) * I;
  const size_t expert_w2s_stride = static_cast<size_t>(nb_h) * nkb;
  const size_t base_row_off = static_cast<size_t>(row0) * I + (sub << 4);
  const size_t scale_row_off = static_cast<size_t>(row0 >> 7) * nkb;

  // Flatten (slot, kb) across the 4 8-lane groups so TP-sharded I = 128, 256, 384 keep 100% lane utilization.
  const uint32_t total_u = K_top * nkb;
  const bool nkb_is_pow2 = (nkb & (nkb - 1)) == 0;
  const uint32_t nkb_shift = nkb_is_pow2 ? static_cast<uint32_t>(__ffs(static_cast<int>(nkb)) - 1) : 0;
  const uint32_t nkb_mask = nkb - 1;
  for (uint32_t u = grp; u < total_u; u += 4) {
    const uint32_t slot = nkb_is_pow2 ? (u >> nkb_shift) : (u / nkb);
    const uint32_t kb = nkb_is_pow2 ? (u & nkb_mask) : (u - slot * nkb);
    const int32_t e = s_ids[slot];
    if (e < 0) continue;

    const float rw = s_wts[slot];
    const uint32_t k_off = kb << 7;
    float2 xf[8];
    load_bf16x16_to_fp32x2(s_act + static_cast<size_t>(slot) * I + k_off + (sub << 4), xf);

    const uint8_t* w2_base = w2 + static_cast<size_t>(e) * expert_w2_stride + base_row_off + k_off;
    const float sc = __ldg(w2s + static_cast<size_t>(e) * expert_w2s_stride + scale_row_off + kb) * rw;
#pragma unroll
    for (uint32_t r = 0; r < kRows; ++r) {
      const uint4 wv = load_w128(w2_base + static_cast<size_t>(r) * I);
      acc[r] = fmaf(dot16_fp8_u4(wv, xf), sc, acc[r]);
    }
  }

#pragma unroll
  for (uint32_t r = 0; r < kRows; ++r) {
    float val = acc[r];
#pragma unroll
    for (uint32_t off = 16; off > 0; off >>= 1) {
      val += __shfl_down_sync(0xffffffff, val, off);
    }
    if (lane == 0 && row0 + r < H) {
      out[row0 + r] = cast<bf16_t>(val * routed_scaling_factor);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

// ---------------------------------------------------------------------------
// Path B (2 <= M <= 16): Expert-deduplicated 4-kernel pipeline
// ---------------------------------------------------------------------------

// Kernel B1: 1-CTA bitonic-sort route compaction (O(1) w.r.t. E, CUDA-Graph safe, 0 GPU->CPU sync).
// meta layout (3 * R + 2 int32s):
//   active_experts[R]   = meta[0 .. R - 1]
//   expert_offsets[R+1] = meta[R .. 2*R]
//   sorted_routes[R]    = meta[2*R + 1 .. 3*R]
//   num_active[1]       = meta[3*R + 1]
template <bool kUsePDL, typename IdT>
__global__ void __launch_bounds__(256) sm120_fp8_block128_moe_compact_routes_kernel(
    int32_t* __restrict__ meta, const IdT* __restrict__ topk_ids, const uint32_t R, const uint32_t E) {
  using namespace device;
  __shared__ uint64_t s_keys[kMaxRoutes];
  __shared__ int32_t s_warp_sums[8];

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31;
  PDLWaitPrimary<kUsePDL>();

  uint64_t val = UINT64_MAX;
  if (tid < R) {
    const int64_t raw = load_gmem_id(topk_ids + tid);
    if (raw >= 0 && static_cast<uint64_t>(raw) < static_cast<uint64_t>(E)) {
      val = (static_cast<uint64_t>(raw) << 16) | static_cast<uint64_t>(tid);
    }
  }

  // Stage 1: Intra-warp bitonic sort (k = 2..32) purely in registers via __shfl_xor_sync.
#pragma unroll
  for (uint32_t k = 2; k <= 32; k <<= 1) {
    const bool asc = (tid & k) == 0;
#pragma unroll
    for (uint32_t j = k >> 1; j > 0; j >>= 1) {
      const uint64_t other = __shfl_xor_sync(0xffffffff, val, j);
      const bool want_min = (asc == ((tid & j) == 0));
      val = want_min ? (val < other ? val : other) : (val > other ? val : other);
    }
  }
  s_keys[tid] = val;
  __syncthreads();

  // Stage 2: Cross-warp stages (k = 64, 128, 256) with intra-warp tail in registers.
#pragma unroll
  for (uint32_t k = 64; k <= kMaxRoutes; k <<= 1) {
    const bool asc = (tid & k) == 0;
    for (uint32_t j = k >> 1; j >= 32; j >>= 1) {
      const uint32_t ixj = tid ^ j;
      if (ixj > tid) {
        const uint64_t a = s_keys[tid];
        const uint64_t b = s_keys[ixj];
        if ((asc && a > b) || (!asc && a < b)) {
          s_keys[tid] = b;
          s_keys[ixj] = a;
        }
      }
      __syncthreads();
    }
    val = s_keys[tid];
#pragma unroll
    for (uint32_t j = 16; j > 0; j >>= 1) {
      const uint64_t other = __shfl_xor_sync(0xffffffff, val, j);
      const bool want_min = (asc == ((tid & j) == 0));
      val = want_min ? (val < other ? val : other) : (val > other ? val : other);
    }
    s_keys[tid] = val;
    __syncthreads();
  }

  int32_t* active_experts = meta;
  int32_t* expert_offsets = meta + R;
  int32_t* sorted_routes = meta + (2 * R + 1);
  int32_t* num_active = meta + (3 * R + 1);

  const uint64_t key = val;
  const bool valid = (key != UINT64_MAX);
  const int32_t expert = valid ? static_cast<int32_t>(key >> 16) : -1;
  const int32_t route = valid ? static_cast<int32_t>(key & 0xFFFFu) : -1;
  if (valid) {
    sorted_routes[tid] = route;
  }

  const int32_t is_head = (valid && (tid == 0 || static_cast<int32_t>(s_keys[tid - 1] >> 16) != expert)) ? 1 : 0;

  // Warp-level inclusive scan + 8-warp prefix scan (2 barriers total).
  int32_t prefix = is_head;
#pragma unroll
  for (uint32_t off = 1; off < 32; off <<= 1) {
    const int32_t n = __shfl_up_sync(0xffffffff, prefix, off);
    if (lane >= off) {
      prefix += n;
    }
  }
  if (lane == 31) {
    s_warp_sums[warp] = prefix;
  }
  __syncthreads();
  if (warp == 0) {
    int32_t wv = (lane < 8) ? s_warp_sums[lane] : 0;
#pragma unroll
    for (uint32_t off = 1; off < 8; off <<= 1) {
      const int32_t n = __shfl_up_sync(0xffffffff, wv, off);
      if (lane >= off) {
        wv += n;
      }
    }
    if (lane < 8) {
      s_warp_sums[lane] = wv;
    }
  }
  __syncthreads();

  const int32_t scan_val = prefix + ((warp > 0) ? s_warp_sums[warp - 1] : 0);
  const int32_t total_unique = s_warp_sums[7];
  if (is_head) {
    const int32_t u = scan_val - 1;
    active_experts[u] = expert;
    expert_offsets[u] = static_cast<int32_t>(tid);
  }
  const bool is_last_valid = valid && (tid == kMaxRoutes - 1 || s_keys[tid + 1] == UINT64_MAX);
  if (is_last_valid) {
    expert_offsets[total_unique] = static_cast<int32_t>(tid + 1);
  }
  if (tid == 0) {
    num_active[0] = total_unique;
    if (total_unique == 0) {
      expert_offsets[0] = 0;
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

// Kernel B2 inner chunk helper: K-slabbed SMEM staging (<= 16 KB for up to 8 tokens at any H)
// and 1x FP8->FP32 weight unpacking shared across all tokens in the chunk. Reads sorted_routes
// directly from L1/L2 at staging & epilogue so zero route arrays occupy live registers.
template <uint32_t kMaxC, bool kExactC, uint32_t kThreads>
__device__ __forceinline__ void w13_grouped_chunk_compute(
    bf16_t* __restrict__ act,
    bf16_t* __restrict__ sx,
    const bf16_t* __restrict__ x,
    const uint8_t* __restrict__ wg_base,
    const uint8_t* __restrict__ wu_base,
    const float* __restrict__ wsg_row,
    const float* __restrict__ wsu_row,
    const int32_t* __restrict__ sorted_routes,
    const uint32_t base,
    const uint32_t cnt,
    const uint32_t row0,
    const uint32_t I,
    const uint32_t H,
    const uint32_t K_top,
    const uint32_t slab_elems,
    const bool need_pre_barrier,
    const uint32_t tid,
    const uint32_t lane,
    const uint32_t grp,
    const uint32_t sub) {
  using namespace device;
  float acc_g[kMaxC];
  float acc_u[kMaxC];
#pragma unroll
  for (uint32_t c = 0; c < kMaxC; ++c) {
    acc_g[c] = 0.0f;
    acc_u[c] = 0.0f;
  }

  for (uint32_t k0 = 0; k0 < H; k0 += slab_elems) {
    const uint32_t slab_len = (H - k0 < slab_elems) ? (H - k0) : slab_elems;
    const uint32_t vec_len = slab_len >> 3;

    if (need_pre_barrier || k0 > 0) {
      __syncthreads();
    }
#pragma unroll
    for (uint32_t c = 0; c < kMaxC; ++c) {
      if (kExactC || c < cnt) {
        const uint32_t rt = static_cast<uint32_t>(load_gmem_i32(sorted_routes + base + c));
        const uint32_t tok = rt / K_top;
        const uint4* src = reinterpret_cast<const uint4*>(x + static_cast<size_t>(tok) * H + k0);
        uint4* dst = reinterpret_cast<uint4*>(sx + static_cast<size_t>(c) * slab_elems);
        for (uint32_t i = tid; i < vec_len; i += kThreads) {
          dst[i] = load_gmem_u4(src + i);
        }
      }
    }
    __syncthreads();

    const uint32_t slab_nkb = slab_len >> 7;
    const uint32_t kb0 = k0 >> 7;
    for (uint32_t kb_loc = grp; kb_loc < slab_nkb; kb_loc += 4) {
      const uint32_t kb = kb0 + kb_loc;
      const uint32_t k_off = kb << 7;
      const uint32_t s_col = (kb_loc << 7) + (sub << 4);
      const float sc_g = __ldg(wsg_row + kb);
      const float sc_u = __ldg(wsu_row + kb);

      // Issue gate & up 16B loads together for DRAM MLP, then unpack each ONCE across all c.
      const uint4 wv_g = load_w128(wg_base + k_off);
      const uint4 wv_u = load_w128(wu_base + k_off);

      float2 wf[8];
      unpack_fp8x16_to_fp32x2(wv_g, wf);
#pragma unroll
      for (uint32_t c = 0; c < kMaxC; ++c) {
        if (kExactC || c < cnt) {
          acc_g[c] = fmaf(dot16_f2_smem(wf, sx + static_cast<size_t>(c) * slab_elems + s_col), sc_g, acc_g[c]);
        }
      }

      unpack_fp8x16_to_fp32x2(wv_u, wf);
#pragma unroll
      for (uint32_t c = 0; c < kMaxC; ++c) {
        if (kExactC || c < cnt) {
          acc_u[c] = fmaf(dot16_f2_smem(wf, sx + static_cast<size_t>(c) * slab_elems + s_col), sc_u, acc_u[c]);
        }
      }
    }
  }

#pragma unroll
  for (uint32_t c = 0; c < kMaxC; ++c) {
    if (kExactC || c < cnt) {
      float g = acc_g[c];
      float u = acc_u[c];
#pragma unroll
      for (uint32_t off = 16; off > 0; off >>= 1) {
        g += __shfl_down_sync(0xffffffff, g, off);
        u += __shfl_down_sync(0xffffffff, u, off);
      }
      if (lane == 0 && row0 < I) {
        const uint32_t rt = static_cast<uint32_t>(load_gmem_i32(sorted_routes + base + c));
        act[static_cast<size_t>(rt) * I + row0] = cast<bf16_t>(device::activation::silu<false>(g) * u);
      }
    }
  }
}

// Kernel B2: Expert-grouped w13 + SwiGLU (K-slabbed SMEM <= 16 KB, zero spills).
template <uint32_t kRowWarps, bool kUsePDL>
__global__ void __launch_bounds__(kRowWarps * 32) sm120_fp8_block128_moe_w13_swiglu_grouped_kernel(
    bf16_t* __restrict__ act,
    const bf16_t* __restrict__ x,
    const uint8_t* __restrict__ w1,
    const float* __restrict__ w1s,
    const int32_t* __restrict__ meta,
    const uint32_t R,
    const uint32_t max_active,
    const uint32_t I,
    const uint32_t H,
    const uint32_t K_top,
    const uint32_t slab_elems) {
  using namespace device;
  static_assert(128 % kRowWarps == 0, "kRowWarps must divide 128");
  constexpr uint32_t kThreads = kRowWarps * 32;

  const uint32_t u = blockIdx.x % max_active;
  const uint32_t n_tile = blockIdx.x / max_active;

  PDLWaitPrimary<kUsePDL>();

  const int32_t* active_experts = meta;
  const int32_t* expert_offsets = meta + R;
  const int32_t* sorted_routes = meta + (2 * R + 1);
  const int32_t* num_active = meta + (3 * R + 1);

  if (u >= static_cast<uint32_t>(load_gmem_i32(num_active))) {
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31;
  const uint32_t grp = lane >> 3;
  const uint32_t sub = lane & 7;
  const uint32_t row0 = n_tile * kRowWarps + warp;
  const uint32_t nkb = H >> 7;
  const uint32_t nb_full = (2 * I) >> 7;

  const uint32_t e = static_cast<uint32_t>(load_gmem_i32(active_experts + u));
  const uint32_t off0 = static_cast<uint32_t>(load_gmem_i32(expert_offsets + u));
  const uint32_t off1 = static_cast<uint32_t>(load_gmem_i32(expert_offsets + u + 1));

  const size_t expert_w_off = static_cast<size_t>(e) * (static_cast<size_t>(2) * I) * H;
  const size_t expert_ws_off = static_cast<size_t>(e) * nb_full * nkb;
  const uint8_t* wg_base = w1 + expert_w_off + static_cast<size_t>(row0) * H + (sub << 4);
  const uint8_t* wu_base = w1 + expert_w_off + static_cast<size_t>(row0 + I) * H + (sub << 4);
  const float* wsg_row = w1s + expert_ws_off + static_cast<size_t>(row0 >> 7) * nkb;
  const float* wsu_row = w1s + expert_ws_off + static_cast<size_t>((row0 + I) >> 7) * nkb;

  extern __shared__ __align__(16) uint8_t smem_raw[];
  bf16_t* sx = reinterpret_cast<bf16_t*>(smem_raw);

  for (uint32_t base = off0; base < off1; base += kMaxChunkM) {
    const uint32_t cnt = (off1 - base < kMaxChunkM) ? (off1 - base) : kMaxChunkM;
    const bool need_pre_barrier = (base > off0);
    switch (cnt) {
      case 1:
        w13_grouped_chunk_compute<1, true, kThreads>(
            act,
            sx,
            x,
            wg_base,
            wu_base,
            wsg_row,
            wsu_row,
            sorted_routes,
            base,
            cnt,
            row0,
            I,
            H,
            K_top,
            slab_elems,
            need_pre_barrier,
            tid,
            lane,
            grp,
            sub);
        break;
      case 2:
        w13_grouped_chunk_compute<2, true, kThreads>(
            act,
            sx,
            x,
            wg_base,
            wu_base,
            wsg_row,
            wsu_row,
            sorted_routes,
            base,
            cnt,
            row0,
            I,
            H,
            K_top,
            slab_elems,
            need_pre_barrier,
            tid,
            lane,
            grp,
            sub);
        break;
      case 3:
        w13_grouped_chunk_compute<3, true, kThreads>(
            act,
            sx,
            x,
            wg_base,
            wu_base,
            wsg_row,
            wsu_row,
            sorted_routes,
            base,
            cnt,
            row0,
            I,
            H,
            K_top,
            slab_elems,
            need_pre_barrier,
            tid,
            lane,
            grp,
            sub);
        break;
      case 4:
        w13_grouped_chunk_compute<4, true, kThreads>(
            act,
            sx,
            x,
            wg_base,
            wu_base,
            wsg_row,
            wsu_row,
            sorted_routes,
            base,
            cnt,
            row0,
            I,
            H,
            K_top,
            slab_elems,
            need_pre_barrier,
            tid,
            lane,
            grp,
            sub);
        break;
      default:
        w13_grouped_chunk_compute<8, false, kThreads>(
            act,
            sx,
            x,
            wg_base,
            wu_base,
            wsg_row,
            wsu_row,
            sorted_routes,
            base,
            cnt,
            row0,
            I,
            H,
            K_top,
            slab_elems,
            need_pre_barrier,
            tid,
            lane,
            grp,
            sub);
        break;
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

// Kernel B3 inner chunk helper: K-slabbed sub-warp partitioned w2 with 1x FP8 weight unpacking
// and zero live route/weight arrays in registers.
template <uint32_t kMaxC, bool kExactC, uint32_t kRows, uint32_t kSubWarpLanes, uint32_t kThreads>
__device__ __forceinline__ void w2_grouped_chunk_compute(
    bf16_t* __restrict__ partial,
    bf16_t* __restrict__ s_act,
    const bf16_t* __restrict__ act,
    const uint8_t* __restrict__ w2_base,
    const float* __restrict__ w2s_row,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ sorted_routes,
    const uint32_t base,
    const uint32_t cnt,
    const uint32_t row0,
    const uint32_t H,
    const uint32_t I,
    const uint32_t slab_elems,
    const bool need_pre_barrier,
    const uint32_t tid,
    const uint32_t sub_lane,
    const uint32_t grp,
    const uint32_t sub) {
  using namespace device;
  constexpr uint32_t kKbStride = kSubWarpLanes >> 3;
  float acc[kRows][kMaxC];
#pragma unroll
  for (uint32_t r = 0; r < kRows; ++r) {
#pragma unroll
    for (uint32_t c = 0; c < kMaxC; ++c) {
      acc[r][c] = 0.0f;
    }
  }

  for (uint32_t k0 = 0; k0 < I; k0 += slab_elems) {
    const uint32_t slab_len = (I - k0 < slab_elems) ? (I - k0) : slab_elems;
    const uint32_t vec_len = slab_len >> 3;

    if (need_pre_barrier || k0 > 0) {
      __syncthreads();
    }
#pragma unroll
    for (uint32_t c = 0; c < kMaxC; ++c) {
      if (kExactC || c < cnt) {
        const uint32_t rt = static_cast<uint32_t>(load_gmem_i32(sorted_routes + base + c));
        const uint4* src = reinterpret_cast<const uint4*>(act + static_cast<size_t>(rt) * I + k0);
        uint4* dst = reinterpret_cast<uint4*>(s_act + static_cast<size_t>(c) * slab_elems);
        for (uint32_t i = tid; i < vec_len; i += kThreads) {
          dst[i] = load_gmem_u4(src + i);
        }
      }
    }
    __syncthreads();

    const uint32_t slab_nkb = slab_len >> 7;
    const uint32_t kb0 = k0 >> 7;
    for (uint32_t kb_loc = grp; kb_loc < slab_nkb; kb_loc += kKbStride) {
      const uint32_t kb = kb0 + kb_loc;
      const uint32_t k_off = kb << 7;
      const uint32_t s_col = (kb_loc << 7) + (sub << 4);
      const float sc = __ldg(w2s_row + kb);

      uint4 wv[kRows];
#pragma unroll
      for (uint32_t r = 0; r < kRows; ++r) {
        wv[r] = load_w128(w2_base + static_cast<size_t>(r) * I + k_off);
      }

#pragma unroll
      for (uint32_t r = 0; r < kRows; ++r) {
        float2 wf[8];
        unpack_fp8x16_to_fp32x2(wv[r], wf);
#pragma unroll
        for (uint32_t c = 0; c < kMaxC; ++c) {
          if (kExactC || c < cnt) {
            acc[r][c] = fmaf(dot16_f2_smem(wf, s_act + static_cast<size_t>(c) * slab_elems + s_col), sc, acc[r][c]);
          }
        }
      }
    }
  }

#pragma unroll
  for (uint32_t r = 0; r < kRows; ++r) {
#pragma unroll
    for (uint32_t c = 0; c < kMaxC; ++c) {
      if (kExactC || c < cnt) {
        float val = acc[r][c];
#pragma unroll
        for (uint32_t off = kSubWarpLanes >> 1; off > 0; off >>= 1) {
          val += __shfl_down_sync(0xffffffff, val, off, kSubWarpLanes);
        }
        if (sub_lane == 0 && row0 + r < H) {
          const uint32_t rt = static_cast<uint32_t>(load_gmem_i32(sorted_routes + base + c));
          const float rw = load_gmem_f32(topk_weights + rt);
          partial[static_cast<size_t>(rt) * H + (row0 + r)] = cast<bf16_t>(val * rw);
        }
      }
    }
  }
}

// Kernel B3: Expert-grouped w2 with sub-warp partitioning and K-slabbed SMEM <= 16 KB.
template <uint32_t kRowWarps, uint32_t kRows, uint32_t kSubWarpLanes, bool kUsePDL>
__global__ void __launch_bounds__(kRowWarps * 32) sm120_fp8_block128_moe_w2_grouped_kernel(
    bf16_t* __restrict__ partial,
    const bf16_t* __restrict__ act,
    const uint8_t* __restrict__ w2,
    const float* __restrict__ w2s,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ meta,
    const uint32_t R,
    const uint32_t max_active,
    const uint32_t H,
    const uint32_t I,
    const uint32_t slab_elems) {
  using namespace device;
  static_assert(kSubWarpLanes == 8 || kSubWarpLanes == 16 || kSubWarpLanes == 32, "kSubWarpLanes must be 8, 16, or 32");
  constexpr uint32_t kSubWarpsPerWarp = 32 / kSubWarpLanes;
  constexpr uint32_t kRowsPerBlock = kRowWarps * kSubWarpsPerWarp * kRows;
  static_assert(128 % kRowsPerBlock == 0, "kRowsPerBlock must divide 128");
  constexpr uint32_t kThreads = kRowWarps * 32;

  const uint32_t u = blockIdx.x % max_active;
  const uint32_t h_tile = blockIdx.x / max_active;

  PDLWaitPrimary<kUsePDL>();

  const int32_t* active_experts = meta;
  const int32_t* expert_offsets = meta + R;
  const int32_t* sorted_routes = meta + (2 * R + 1);
  const int32_t* num_active = meta + (3 * R + 1);

  if (u >= static_cast<uint32_t>(load_gmem_i32(num_active))) {
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31;
  const uint32_t sub_warp = lane / kSubWarpLanes;
  const uint32_t sub_lane = lane & (kSubWarpLanes - 1);
  const uint32_t grp = sub_lane >> 3;
  const uint32_t sub = sub_lane & 7;
  const uint32_t row0 = (h_tile * (kRowWarps * kSubWarpsPerWarp) + (warp * kSubWarpsPerWarp + sub_warp)) * kRows;
  const uint32_t nkb = I >> 7;
  const uint32_t nb_h = H >> 7;

  const uint32_t e = static_cast<uint32_t>(load_gmem_i32(active_experts + u));
  const uint32_t off0 = static_cast<uint32_t>(load_gmem_i32(expert_offsets + u));
  const uint32_t off1 = static_cast<uint32_t>(load_gmem_i32(expert_offsets + u + 1));

  const size_t expert_w2_off = static_cast<size_t>(e) * static_cast<size_t>(H) * I;
  const size_t expert_w2s_off = static_cast<size_t>(e) * static_cast<size_t>(nb_h) * nkb;
  const uint8_t* w2_base = w2 + expert_w2_off + static_cast<size_t>(row0) * I + (sub << 4);
  const float* w2s_row = w2s + expert_w2s_off + static_cast<size_t>(row0 >> 7) * nkb;

  extern __shared__ __align__(16) uint8_t smem_raw[];
  bf16_t* s_act = reinterpret_cast<bf16_t*>(smem_raw);

  for (uint32_t base = off0; base < off1; base += kMaxChunkM) {
    const uint32_t cnt = (off1 - base < kMaxChunkM) ? (off1 - base) : kMaxChunkM;
    const bool need_pre_barrier = (base > off0);
    switch (cnt) {
      case 1:
        w2_grouped_chunk_compute<1, true, kRows, kSubWarpLanes, kThreads>(
            partial,
            s_act,
            act,
            w2_base,
            w2s_row,
            topk_weights,
            sorted_routes,
            base,
            cnt,
            row0,
            H,
            I,
            slab_elems,
            need_pre_barrier,
            tid,
            sub_lane,
            grp,
            sub);
        break;
      case 2:
        w2_grouped_chunk_compute<2, true, kRows, kSubWarpLanes, kThreads>(
            partial,
            s_act,
            act,
            w2_base,
            w2s_row,
            topk_weights,
            sorted_routes,
            base,
            cnt,
            row0,
            H,
            I,
            slab_elems,
            need_pre_barrier,
            tid,
            sub_lane,
            grp,
            sub);
        break;
      case 3:
        w2_grouped_chunk_compute<3, true, kRows, kSubWarpLanes, kThreads>(
            partial,
            s_act,
            act,
            w2_base,
            w2s_row,
            topk_weights,
            sorted_routes,
            base,
            cnt,
            row0,
            H,
            I,
            slab_elems,
            need_pre_barrier,
            tid,
            sub_lane,
            grp,
            sub);
        break;
      case 4:
        w2_grouped_chunk_compute<4, true, kRows, kSubWarpLanes, kThreads>(
            partial,
            s_act,
            act,
            w2_base,
            w2s_row,
            topk_weights,
            sorted_routes,
            base,
            cnt,
            row0,
            H,
            I,
            slab_elems,
            need_pre_barrier,
            tid,
            sub_lane,
            grp,
            sub);
        break;
      default:
        w2_grouped_chunk_compute<8, false, kRows, kSubWarpLanes, kThreads>(
            partial,
            s_act,
            act,
            w2_base,
            w2s_row,
            topk_weights,
            sorted_routes,
            base,
            cnt,
            row0,
            H,
            I,
            slab_elems,
            need_pre_barrier,
            tid,
            sub_lane,
            grp,
            sub);
        break;
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

// Kernel B4: Deterministic FP32 slot combine + routed_scaling_factor into out[M, H].
template <bool kUsePDL, typename IdT>
__global__ void __launch_bounds__(256) sm120_fp8_block128_moe_combine_kernel(
    bf16_t* __restrict__ out,
    const bf16_t* __restrict__ partial,
    const IdT* __restrict__ topk_ids,
    const uint32_t E,
    const uint32_t H,
    const uint32_t K_top,
    const float routed_scaling_factor) {
  using namespace device;
  const uint32_t h = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t t = blockIdx.y;

  // Unconditional PDL wait/trigger outside `if (h < H)` for clean convergence across all H.
  PDLWaitPrimary<kUsePDL>();

  if (h < H) {
    float sum = 0.0f;
    const size_t base_route = static_cast<size_t>(t) * K_top;
    for (uint32_t slot = 0; slot < K_top; ++slot) {
      const int64_t raw = load_gmem_id(topk_ids + base_route + slot);
      if (raw >= 0 && static_cast<uint64_t>(raw) < static_cast<uint64_t>(E)) {
        sum += cast<fp32_t>(load_gmem_bf16(partial + (base_route + slot) * H + h));
      }
    }
    out[static_cast<size_t>(t) * H + h] = cast<bf16_t>(sum * routed_scaling_factor);
  }

  PDLTriggerSecondary<kUsePDL>();
}

// ---------------------------------------------------------------------------
// Host Entry Point
// ---------------------------------------------------------------------------

inline bool ranges_overlap(const void* a, const size_t a_bytes, const void* b, const size_t b_bytes) {
  const auto a_begin = reinterpret_cast<uintptr_t>(a);
  const auto b_begin = reinterpret_cast<uintptr_t>(b);
  const bool disjoint = (b_begin >= a_begin) ? (b_begin - a_begin >= a_bytes) : (a_begin - b_begin >= b_bytes);
  return !disjoint;
}

template <bool kUsePDL, bool kIsInt64Ids>
struct Sm120Fp8Block128MoeKernel {
  using IdT = std::conditional_t<kIsInt64Ids, int64_t, int32_t>;

  static void run_m1(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w1,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView w1s,
      const tvm::ffi::TensorView w2s,
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView topk_weights,
      const tvm::ffi::TensorView act,
      const tvm::ffi::TensorView out,
      const double routed_scaling_factor) {
    using namespace host;

    auto M = SymbolicSize{"M"};
    auto H = SymbolicSize{"H"};
    auto E = SymbolicSize{"E"};
    auto TwoI = SymbolicSize{"TwoI"};
    auto I = SymbolicSize{"I"};
    auto KTop = SymbolicSize{"KTop"};
    auto NB1 = SymbolicSize{"NB1"};
    auto KB1 = SymbolicSize{"KB1"};
    auto NB2 = SymbolicSize{"NB2"};
    auto KB2 = SymbolicSize{"KB2"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(x);
    TensorMatcher({E, TwoI, H}).with_dtype<fp8_e4m3_t>().with_device(device).ensure_alignment(16).verify(w1);
    TensorMatcher({E, H, I}).with_dtype<fp8_e4m3_t>().with_device(device).ensure_alignment(16).verify(w2);
    TensorMatcher({E, NB1, KB1}).with_dtype<fp32_t>().with_device(device).ensure_alignment(4).verify(w1s);
    TensorMatcher({E, NB2, KB2}).with_dtype<fp32_t>().with_device(device).ensure_alignment(4).verify(w2s);
    TensorMatcher({M, KTop}).with_dtype<IdT>().with_device(device).verify(topk_ids);
    TensorMatcher({M, KTop}).with_dtype<fp32_t>().with_device(device).ensure_alignment(4).verify(topk_weights);
    TensorMatcher({KTop, I}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(act);
    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device).ensure_alignment(2).verify(out);

    CHECK_HOST(reinterpret_cast<uintptr_t>(topk_ids.data_ptr()) % sizeof(IdT) == 0) << "topk_ids pointer is misaligned";

    const int64_t m_i64 = M.unwrap();
    const int64_t h_i64 = H.unwrap();
    const int64_t e_i64 = E.unwrap();
    const int64_t two_i_i64 = TwoI.unwrap();
    const int64_t i_i64 = I.unwrap();
    const int64_t k_top_i64 = KTop.unwrap();

    constexpr int64_t kBlockI64 = static_cast<int64_t>(kFp8BlockSize);
    constexpr int64_t kMaxI32 = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    constexpr int64_t kMaxU32 = static_cast<int64_t>(std::numeric_limits<uint32_t>::max());

    CHECK_HOST(m_i64 == 1) << "run_m1 requires M == 1, got " << m_i64;
    CHECK_HOST(k_top_i64 >= 1 && k_top_i64 <= static_cast<int64_t>(kMaxTopK))
        << "K_top must be in [1, " << kMaxTopK << "], got " << k_top_i64;
    CHECK_HOST(e_i64 >= 1 && e_i64 <= kMaxI32) << "E out of range: " << e_i64;
    CHECK_HOST(h_i64 >= kBlockI64 && h_i64 <= kMaxU32 - kBlockI64 && h_i64 % kBlockI64 == 0)
        << "H must be a positive multiple of 128, got " << h_i64;
    CHECK_HOST(i_i64 >= kBlockI64 && i_i64 <= (kMaxU32 - kBlockI64) / 2 && i_i64 % kBlockI64 == 0)
        << "I must be a positive multiple of 128, got " << i_i64;
    CHECK_HOST(two_i_i64 == 2 * i_i64) << "w1 dim1 must equal 2 * I";
    CHECK_HOST(NB1.unwrap() == (2 * i_i64) / kBlockI64 && KB1.unwrap() == h_i64 / kBlockI64)
        << "w1_scale shape mismatch";
    CHECK_HOST(NB2.unwrap() == h_i64 / kBlockI64 && KB2.unwrap() == i_i64 / kBlockI64) << "w2_scale shape mismatch";

    const uint32_t e = static_cast<uint32_t>(e_i64);
    const uint32_t i = static_cast<uint32_t>(i_i64);
    const uint32_t h = static_cast<uint32_t>(h_i64);
    const uint32_t k_top = static_cast<uint32_t>(k_top_i64);

    const size_t x_bytes = static_cast<size_t>(h) * sizeof(bf16_t);
    const size_t act_bytes = static_cast<size_t>(k_top) * i * sizeof(bf16_t);
    CHECK_HOST(
        !ranges_overlap(act.data_ptr(), act_bytes, x.data_ptr(), x_bytes) &&
        !ranges_overlap(act.data_ptr(), act_bytes, out.data_ptr(), x_bytes))
        << "act workspace must not overlap x or out";

    const size_t smem1 = (static_cast<size_t>(h) * sizeof(bf16_t) + 15) & ~size_t(15);
    const size_t smem2 = ((static_cast<size_t>(k_top) * i * sizeof(bf16_t) + 15) & ~size_t(15)) +
                         ((static_cast<size_t>(k_top) * sizeof(int32_t) + 15) & ~size_t(15)) +
                         ((static_cast<size_t>(k_top) * sizeof(float) + 15) & ~size_t(15));
    CHECK_HOST(smem1 <= kMaxDynamicSmemBytes && smem2 <= kMaxDynamicSmemBytes)
        << "Required dynamic shared memory exceeds " << kMaxDynamicSmemBytes << " B limit";

    const DLDevice dev = device.unwrap();

    // Kernel 1 (w13 + SwiGLU): 4x1 for I <= 256, 4x2 for I in [512, 1024], 8x2 for I >= 1536.
    if (i <= 256) {
      constexpr uint32_t kRW = 4;
      constexpr uint32_t kR = 1;
      const int64_t g1_i64 = (i_i64 / (kRW * kR)) * k_top_i64;
      CHECK_HOST(g1_i64 <= kMaxI32) << "Kernel 1 grid overflow";
      LaunchKernel(static_cast<uint32_t>(g1_i64), kRW * 32, dev, smem1)
          .config({.use_pdl = kUsePDL})(
              sm120_fp8_block128_moe_w13_swiglu_m1_kernel<kRW, kR, kUsePDL, IdT>,
              static_cast<bf16_t*>(act.data_ptr()),
              static_cast<const bf16_t*>(x.data_ptr()),
              static_cast<const uint8_t*>(w1.data_ptr()),
              static_cast<const float*>(w1s.data_ptr()),
              static_cast<const IdT*>(topk_ids.data_ptr()),
              e,
              i,
              h,
              k_top);
    } else if (i <= 1024) {
      constexpr uint32_t kRW = 4;
      constexpr uint32_t kR = 2;
      const int64_t g1_i64 = (i_i64 / (kRW * kR)) * k_top_i64;
      CHECK_HOST(g1_i64 <= kMaxI32) << "Kernel 1 grid overflow";
      LaunchKernel(static_cast<uint32_t>(g1_i64), kRW * 32, dev, smem1)
          .config({.use_pdl = kUsePDL})(
              sm120_fp8_block128_moe_w13_swiglu_m1_kernel<kRW, kR, kUsePDL, IdT>,
              static_cast<bf16_t*>(act.data_ptr()),
              static_cast<const bf16_t*>(x.data_ptr()),
              static_cast<const uint8_t*>(w1.data_ptr()),
              static_cast<const float*>(w1s.data_ptr()),
              static_cast<const IdT*>(topk_ids.data_ptr()),
              e,
              i,
              h,
              k_top);
    } else {
      constexpr uint32_t kRW = 8;
      constexpr uint32_t kR = 2;
      const int64_t g1_i64 = (i_i64 / (kRW * kR)) * k_top_i64;
      CHECK_HOST(g1_i64 <= kMaxI32) << "Kernel 1 grid overflow";
      LaunchKernel(static_cast<uint32_t>(g1_i64), kRW * 32, dev, smem1)
          .config({.use_pdl = kUsePDL})(
              sm120_fp8_block128_moe_w13_swiglu_m1_kernel<kRW, kR, kUsePDL, IdT>,
              static_cast<bf16_t*>(act.data_ptr()),
              static_cast<const bf16_t*>(x.data_ptr()),
              static_cast<const uint8_t*>(w1.data_ptr()),
              static_cast<const float*>(w1s.data_ptr()),
              static_cast<const IdT*>(topk_ids.data_ptr()),
              e,
              i,
              h,
              k_top);
    }

    // Kernel 2 (w2 + weighted sum): 4 warps/CTA for H <= 2048, 8 warps/CTA for H >= 4096.
    if (h <= 2048) {
      constexpr uint32_t kRW = 4;
      constexpr uint32_t kR = 2;
      const uint32_t g2 = h / (kRW * kR);
      LaunchKernel(g2, kRW * 32, dev, smem2)
          .config({.use_pdl = kUsePDL})(
              sm120_fp8_block128_moe_w2_sum_m1_kernel<kRW, kR, kUsePDL, IdT>,
              static_cast<bf16_t*>(out.data_ptr()),
              static_cast<const bf16_t*>(act.data_ptr()),
              static_cast<const uint8_t*>(w2.data_ptr()),
              static_cast<const float*>(w2s.data_ptr()),
              static_cast<const IdT*>(topk_ids.data_ptr()),
              static_cast<const float*>(topk_weights.data_ptr()),
              e,
              h,
              i,
              k_top,
              static_cast<float>(routed_scaling_factor));
    } else {
      constexpr uint32_t kRW = 8;
      constexpr uint32_t kR = 2;
      const uint32_t g2 = h / (kRW * kR);
      LaunchKernel(g2, kRW * 32, dev, smem2)
          .config({.use_pdl = kUsePDL})(
              sm120_fp8_block128_moe_w2_sum_m1_kernel<kRW, kR, kUsePDL, IdT>,
              static_cast<bf16_t*>(out.data_ptr()),
              static_cast<const bf16_t*>(act.data_ptr()),
              static_cast<const uint8_t*>(w2.data_ptr()),
              static_cast<const float*>(w2s.data_ptr()),
              static_cast<const IdT*>(topk_ids.data_ptr()),
              static_cast<const float*>(topk_weights.data_ptr()),
              e,
              h,
              i,
              k_top,
              static_cast<float>(routed_scaling_factor));
    }
  }

  static void run_grouped(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w1,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView w1s,
      const tvm::ffi::TensorView w2s,
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView topk_weights,
      const tvm::ffi::TensorView meta,
      const tvm::ffi::TensorView act,
      const tvm::ffi::TensorView partial,
      const tvm::ffi::TensorView out,
      const double routed_scaling_factor) {
    using namespace host;

    auto M = SymbolicSize{"M"};
    auto H = SymbolicSize{"H"};
    auto E = SymbolicSize{"E"};
    auto TwoI = SymbolicSize{"TwoI"};
    auto I = SymbolicSize{"I"};
    auto KTop = SymbolicSize{"KTop"};
    auto NB1 = SymbolicSize{"NB1"};
    auto KB1 = SymbolicSize{"KB1"};
    auto NB2 = SymbolicSize{"NB2"};
    auto KB2 = SymbolicSize{"KB2"};
    auto R = SymbolicSize{"R"};
    auto MetaLen = SymbolicSize{"MetaLen"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(x);
    TensorMatcher({E, TwoI, H}).with_dtype<fp8_e4m3_t>().with_device(device).ensure_alignment(16).verify(w1);
    TensorMatcher({E, H, I}).with_dtype<fp8_e4m3_t>().with_device(device).ensure_alignment(16).verify(w2);
    TensorMatcher({E, NB1, KB1}).with_dtype<fp32_t>().with_device(device).ensure_alignment(4).verify(w1s);
    TensorMatcher({E, NB2, KB2}).with_dtype<fp32_t>().with_device(device).ensure_alignment(4).verify(w2s);
    TensorMatcher({M, KTop}).with_dtype<IdT>().with_device(device).verify(topk_ids);
    TensorMatcher({M, KTop}).with_dtype<fp32_t>().with_device(device).ensure_alignment(4).verify(topk_weights);
    TensorMatcher({MetaLen}).with_dtype<int32_t>().with_device(device).ensure_alignment(4).verify(meta);
    TensorMatcher({R, I}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(act);
    TensorMatcher({R, H}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(partial);
    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device).ensure_alignment(2).verify(out);

    CHECK_HOST(reinterpret_cast<uintptr_t>(topk_ids.data_ptr()) % sizeof(IdT) == 0) << "topk_ids pointer is misaligned";

    const int64_t m_i64 = M.unwrap();
    const int64_t h_i64 = H.unwrap();
    const int64_t e_i64 = E.unwrap();
    const int64_t two_i_i64 = TwoI.unwrap();
    const int64_t i_i64 = I.unwrap();
    const int64_t k_top_i64 = KTop.unwrap();
    const int64_t r_i64 = R.unwrap();

    constexpr int64_t kBlockI64 = static_cast<int64_t>(kFp8BlockSize);
    constexpr int64_t kMaxI32 = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    constexpr int64_t kMaxU32 = static_cast<int64_t>(std::numeric_limits<uint32_t>::max());

    CHECK_HOST(m_i64 >= 1 && m_i64 <= static_cast<int64_t>(kMaxM))
        << "M must be in [1, " << kMaxM << "], got " << m_i64;
    CHECK_HOST(k_top_i64 >= 1 && k_top_i64 <= static_cast<int64_t>(kMaxTopK))
        << "K_top must be in [1, " << kMaxTopK << "], got " << k_top_i64;
    CHECK_HOST(r_i64 == m_i64 * k_top_i64 && r_i64 <= static_cast<int64_t>(kMaxRoutes))
        << "M * K_top must be <= " << kMaxRoutes << ", got " << r_i64;
    CHECK_HOST(MetaLen.unwrap() >= 3 * r_i64 + 2) << "meta buffer too small";
    CHECK_HOST(e_i64 >= 1 && e_i64 <= kMaxI32) << "E out of range: " << e_i64;
    CHECK_HOST(h_i64 >= kBlockI64 && h_i64 <= kMaxU32 - kBlockI64 && h_i64 % kBlockI64 == 0)
        << "H must be a positive multiple of 128, got " << h_i64;
    CHECK_HOST(i_i64 >= kBlockI64 && i_i64 <= (kMaxU32 - kBlockI64) / 2 && i_i64 % kBlockI64 == 0)
        << "I must be a positive multiple of 128, got " << i_i64;
    CHECK_HOST(two_i_i64 == 2 * i_i64) << "w1 dim1 must equal 2 * I";
    CHECK_HOST(NB1.unwrap() == (2 * i_i64) / kBlockI64 && KB1.unwrap() == h_i64 / kBlockI64)
        << "w1_scale shape mismatch";
    CHECK_HOST(NB2.unwrap() == h_i64 / kBlockI64 && KB2.unwrap() == i_i64 / kBlockI64) << "w2_scale shape mismatch";

    const uint32_t m = static_cast<uint32_t>(m_i64);
    const uint32_t e = static_cast<uint32_t>(e_i64);
    const uint32_t i = static_cast<uint32_t>(i_i64);
    const uint32_t h = static_cast<uint32_t>(h_i64);
    const uint32_t k_top = static_cast<uint32_t>(k_top_i64);
    const uint32_t r = static_cast<uint32_t>(r_i64);
    const int64_t max_active_i64 = (e_i64 < r_i64) ? e_i64 : r_i64;
    const uint32_t max_active = static_cast<uint32_t>(max_active_i64);

    const size_t x_bytes = static_cast<size_t>(m) * h * sizeof(bf16_t);
    const size_t act_bytes = static_cast<size_t>(r) * i * sizeof(bf16_t);
    const size_t partial_bytes = static_cast<size_t>(r) * h * sizeof(bf16_t);
    const size_t meta_bytes = static_cast<size_t>(3 * r + 2) * sizeof(int32_t);
    CHECK_HOST(
        !ranges_overlap(act.data_ptr(), act_bytes, x.data_ptr(), x_bytes) &&
        !ranges_overlap(act.data_ptr(), act_bytes, out.data_ptr(), x_bytes) &&
        !ranges_overlap(partial.data_ptr(), partial_bytes, x.data_ptr(), x_bytes) &&
        !ranges_overlap(partial.data_ptr(), partial_bytes, out.data_ptr(), x_bytes) &&
        !ranges_overlap(partial.data_ptr(), partial_bytes, act.data_ptr(), act_bytes) &&
        !ranges_overlap(meta.data_ptr(), meta_bytes, x.data_ptr(), x_bytes) &&
        !ranges_overlap(meta.data_ptr(), meta_bytes, out.data_ptr(), x_bytes) &&
        !ranges_overlap(meta.data_ptr(), meta_bytes, act.data_ptr(), act_bytes) &&
        !ranges_overlap(meta.data_ptr(), meta_bytes, partial.data_ptr(), partial_bytes))
        << "scratch buffers must not overlap each other or x/out";

    // Adaptive K-slabbed SMEM keeps dynamic shared memory <= 16 KB (5+ CTAs/SM capacity) while
    // supporting up to 8 routes/expert in a single weight stream for any H/I.
    const uint32_t max_c = (r < kMaxChunkM) ? r : kMaxChunkM;
    const uint32_t slab_cap = (max_c <= 4) ? 2048u : 1024u;
    const uint32_t slab_h = (h < slab_cap) ? h : slab_cap;
    const uint32_t slab_i = (i < slab_cap) ? i : slab_cap;
    const size_t smem_b2 = static_cast<size_t>(max_c) * slab_h * sizeof(bf16_t);
    const size_t smem_b3 = static_cast<size_t>(max_c) * slab_i * sizeof(bf16_t);
    CHECK_HOST(smem_b2 <= kMaxDynamicSmemBytes && smem_b3 <= kMaxDynamicSmemBytes)
        << "Grouped dynamic SMEM exceeds " << kMaxDynamicSmemBytes << " B limit";

    const DLDevice dev = device.unwrap();

    // Kernel B1: Warp-shuffle bitonic-sort route compaction (1 CTA x 256 threads).
    LaunchKernel(1, 256, dev, 0)
        .config({.use_pdl = kUsePDL})(
            sm120_fp8_block128_moe_compact_routes_kernel<kUsePDL, IdT>,
            static_cast<int32_t*>(meta.data_ptr()),
            static_cast<const IdT*>(topk_ids.data_ptr()),
            r,
            e);

    // Kernel B2: Expert-grouped w13 + SwiGLU.
    if (i == 128) {
      constexpr uint32_t kRW = 4;
      const int64_t g_b2_i64 = max_active_i64 * (i_i64 / kRW);
      CHECK_HOST(g_b2_i64 <= kMaxI32) << "Kernel B2 grid overflow";
      LaunchKernel(static_cast<uint32_t>(g_b2_i64), kRW * 32, dev, smem_b2)
          .config({.use_pdl = kUsePDL})(
              sm120_fp8_block128_moe_w13_swiglu_grouped_kernel<kRW, kUsePDL>,
              static_cast<bf16_t*>(act.data_ptr()),
              static_cast<const bf16_t*>(x.data_ptr()),
              static_cast<const uint8_t*>(w1.data_ptr()),
              static_cast<const float*>(w1s.data_ptr()),
              static_cast<const int32_t*>(meta.data_ptr()),
              r,
              max_active,
              i,
              h,
              k_top,
              slab_h);
    } else {
      constexpr uint32_t kRW = 8;
      const int64_t g_b2_i64 = max_active_i64 * (i_i64 / kRW);
      CHECK_HOST(g_b2_i64 <= kMaxI32) << "Kernel B2 grid overflow";
      LaunchKernel(static_cast<uint32_t>(g_b2_i64), kRW * 32, dev, smem_b2)
          .config({.use_pdl = kUsePDL})(
              sm120_fp8_block128_moe_w13_swiglu_grouped_kernel<kRW, kUsePDL>,
              static_cast<bf16_t*>(act.data_ptr()),
              static_cast<const bf16_t*>(x.data_ptr()),
              static_cast<const uint8_t*>(w1.data_ptr()),
              static_cast<const float*>(w1s.data_ptr()),
              static_cast<const int32_t*>(meta.data_ptr()),
              r,
              max_active,
              i,
              h,
              k_top,
              slab_h);
    }

    // Kernel B3: Expert-grouped w2 with sub-warp partitioning.
    if (i == 128) {
      constexpr uint32_t kRW = 8;
      constexpr uint32_t kR = 1;
      constexpr uint32_t kSW = 8;
      constexpr uint32_t kRPB = kRW * (32 / kSW) * kR;  // 32 rows/CTA
      const int64_t g_b3_i64 = max_active_i64 * (h_i64 / kRPB);
      CHECK_HOST(g_b3_i64 <= kMaxI32) << "Kernel B3 grid overflow";
      LaunchKernel(static_cast<uint32_t>(g_b3_i64), kRW * 32, dev, smem_b3)
          .config({.use_pdl = kUsePDL})(
              sm120_fp8_block128_moe_w2_grouped_kernel<kRW, kR, kSW, kUsePDL>,
              static_cast<bf16_t*>(partial.data_ptr()),
              static_cast<const bf16_t*>(act.data_ptr()),
              static_cast<const uint8_t*>(w2.data_ptr()),
              static_cast<const float*>(w2s.data_ptr()),
              static_cast<const float*>(topk_weights.data_ptr()),
              static_cast<const int32_t*>(meta.data_ptr()),
              r,
              max_active,
              h,
              i,
              slab_i);
    } else if (i == 256) {
      constexpr uint32_t kRW = 8;
      constexpr uint32_t kR = 2;
      constexpr uint32_t kSW = 16;
      constexpr uint32_t kRPB = kRW * (32 / kSW) * kR;  // 32 rows/CTA
      const int64_t g_b3_i64 = max_active_i64 * (h_i64 / kRPB);
      CHECK_HOST(g_b3_i64 <= kMaxI32) << "Kernel B3 grid overflow";
      LaunchKernel(static_cast<uint32_t>(g_b3_i64), kRW * 32, dev, smem_b3)
          .config({.use_pdl = kUsePDL})(
              sm120_fp8_block128_moe_w2_grouped_kernel<kRW, kR, kSW, kUsePDL>,
              static_cast<bf16_t*>(partial.data_ptr()),
              static_cast<const bf16_t*>(act.data_ptr()),
              static_cast<const uint8_t*>(w2.data_ptr()),
              static_cast<const float*>(w2s.data_ptr()),
              static_cast<const float*>(topk_weights.data_ptr()),
              static_cast<const int32_t*>(meta.data_ptr()),
              r,
              max_active,
              h,
              i,
              slab_i);
    } else {
      constexpr uint32_t kRW = 8;
      constexpr uint32_t kR = 2;
      constexpr uint32_t kSW = 32;
      constexpr uint32_t kRPB = kRW * (32 / kSW) * kR;  // 16 rows/CTA
      const int64_t g_b3_i64 = max_active_i64 * (h_i64 / kRPB);
      CHECK_HOST(g_b3_i64 <= kMaxI32) << "Kernel B3 grid overflow";
      LaunchKernel(static_cast<uint32_t>(g_b3_i64), kRW * 32, dev, smem_b3)
          .config({.use_pdl = kUsePDL})(
              sm120_fp8_block128_moe_w2_grouped_kernel<kRW, kR, kSW, kUsePDL>,
              static_cast<bf16_t*>(partial.data_ptr()),
              static_cast<const bf16_t*>(act.data_ptr()),
              static_cast<const uint8_t*>(w2.data_ptr()),
              static_cast<const float*>(w2s.data_ptr()),
              static_cast<const float*>(topk_weights.data_ptr()),
              static_cast<const int32_t*>(meta.data_ptr()),
              r,
              max_active,
              h,
              i,
              slab_i);
    }

    // Kernel B4: Deterministic FP32 slot combine + routed_scaling_factor into out[M, H].
    const uint32_t g_b4_x = (h + 255) / 256;
    LaunchKernel(dim3(g_b4_x, m), 256, dev, 0)
        .config({.use_pdl = kUsePDL})(
            sm120_fp8_block128_moe_combine_kernel<kUsePDL, IdT>,
            static_cast<bf16_t*>(out.data_ptr()),
            static_cast<const bf16_t*>(partial.data_ptr()),
            static_cast<const IdT*>(topk_ids.data_ptr()),
            e,
            h,
            k_top,
            static_cast<float>(routed_scaling_factor));
  }
};

}  // namespace sglang
