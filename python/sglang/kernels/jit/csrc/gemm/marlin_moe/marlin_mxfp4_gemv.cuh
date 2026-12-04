// Hopper (SM90) Fused MXFP4 MoE Decode GEMV Pipeline (Marlin Weight Layout).
//
// Specialized for small-batch EP decode (e.g. M <= 64, ~1-4 tokens per active
// local expert) on BF16 activations with Marlin-repacked MXFP4 weights (group_size=32,
// E8M0 scales) and gated SiTU activation:
//   1. mxfp4_gemv_route_kernel: single-CTA active-only expert histogram, prefix sum,
//      active-expert compaction, and route scatter (replaces moe_align_block_size
//      + workspace memset).
//   2. marlin_mxfp4_gemv_gate_up_situ_kernel: persistent PDL kernel reading Marlin
//      MXFP4 weights directly via __ldg (zero SMEM weight staging, zero HBM locks/C_tmp),
//      computing Gate + Up simultaneously via Tensor Core mma.m16n8k16 with 100% exact
//      E8M0/E2M1 BF16 dequantization, SMEM warp K-reduction, and fused FP32 SiTU
//      writing directly into intermediate_cache2 (eliminates intermediate_cache1
//      allocation, HBM traffic, and standalone SiTU launch).
//   3. marlin_mxfp4_gemv_down_kernel: persistent PDL direct-__ldg MXFP4 GEMM2 with
//      SMEM warp K-reduction and fused FP32 topk_weights multiply writing into
//      intermediate_cache3 for deterministic moe_topk_sum_masked reduction.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/activation.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace sglang {

namespace marlin_mxfp4_gemv {

static constexpr int kMaxLocalExperts = 128;
static constexpr int kRouteThreads = 256;
static constexpr int kGemvWarps = 4;
static constexpr int kGemvThreads = kGemvWarps * 32;  // 128
static constexpr int kChunkM = 16;
static constexpr int kTileN = 64;
static constexpr int kRedStride = kTileN + 4;  // 68 floats: bank-conflict-free SMEM reduction

SGL_DEVICE __nv_bfloat162 e8m0_byte_to_bf16x2(uint32_t byte_val) {
  const uint32_t bf = (byte_val & 0xFFu) << 7;
  const uint32_t packed = bf | (bf << 16);
  return *reinterpret_cast<const __nv_bfloat162*>(&packed);
}

// Exact bit-identical dequant of 4 packed E2M1 nibbles (two BF16x2 fragments)
// with Marlin's 2^126 bias + E8M0 scale, exact across all e in [0, 254].
SGL_DEVICE void dequant_mxfp4_4(uint32_t q, __nv_bfloat162 scale2, uint32_t& b0_u32, uint32_t& b1_u32) {
  constexpr uint32_t kBias2U32 = 0x7E807E80u;  // (2^126, 2^126) in BF16x2
  const __nv_bfloat162 bias2 = *reinterpret_cast<const __nv_bfloat162*>(&kBias2U32);
  const uint32_t out1 = (q & 0x80008000u) | ((q & 0x70007000u) >> 6);
  const uint32_t q4 = q << 4;
  const uint32_t out2 = (q4 & 0x80008000u) | ((q4 & 0x70007000u) >> 6);
  __nv_bfloat162 f0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&out2), bias2);
  __nv_bfloat162 f1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&out1), bias2);
  f0 = __hmul2(f0, scale2);
  f1 = __hmul2(f1, scale2);
  b0_u32 = *reinterpret_cast<const uint32_t*>(&f0);
  b1_u32 = *reinterpret_cast<const uint32_t*>(&f1);
}

SGL_DEVICE void mma_m16n8k16_bf16(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0;
  (void)d1;
  (void)d2;
  (void)d3;
  (void)a0;
  (void)a1;
  (void)a2;
  (void)a3;
  (void)b0;
  (void)b1;
#endif
}

template <bool kHasLinearBeta>
SGL_DEVICE float
situ_activate_fp32(float g, float u, float beta, float inv_beta, float linear_beta, float inv_linear_beta) {
  const float gate_out = beta * tanhf(g * inv_beta) * device::activation::sigmoid(g);
  float up_out;
  if constexpr (kHasLinearBeta) {
    up_out = linear_beta * tanhf(u * inv_linear_beta);
  } else {
    up_out = u;
  }
  return gate_out * up_out;
}

// ---------------------------------------------------------------------------
// 1. Single-block active-only route compaction kernel
// ---------------------------------------------------------------------------
template <typename idx_t, bool kUsePDL>
__global__ __launch_bounds__(kRouteThreads) void mxfp4_gemv_route_kernel(
    const idx_t* __restrict__ topk_ids,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ active_experts,
    int32_t* __restrict__ route_ids,
    int32_t* __restrict__ num_active_out,
    int num_routes,
    int num_experts) {
  __shared__ int32_t s_counts[kMaxLocalExperts];
  __shared__ int32_t s_offsets[kMaxLocalExperts + 1];
  __shared__ int32_t s_cursors[kMaxLocalExperts];

  const int tid = threadIdx.x;
  if (tid < num_experts) {
    s_counts[tid] = 0;
  }
  __syncthreads();

  device::PDLWaitPrimary<kUsePDL>();

  for (int i = tid; i < num_routes; i += kRouteThreads) {
    const int64_t e = static_cast<int64_t>(topk_ids[i]);
    if (e >= 0 && e < num_experts) {
      atomicAdd(&s_counts[e], 1);
    }
  }
  __syncthreads();

  // Prefix sum + active expert list compaction (E <= 128, single warp).
  if (tid == 0) {
    int32_t sum = 0;
    int32_t n_act = 0;
    for (int e = 0; e < num_experts; ++e) {
      s_offsets[e] = sum;
      s_cursors[e] = sum;
      const int32_t c = s_counts[e];
      if (c > 0) {
        active_experts[n_act++] = e;
      }
      sum += c;
    }
    s_offsets[num_experts] = sum;
    num_active_out[0] = n_act;
  }
  __syncthreads();

  if (tid <= num_experts) {
    expert_offsets[tid] = s_offsets[tid];
  }

  for (int i = tid; i < num_routes; i += kRouteThreads) {
    const int64_t e = static_cast<int64_t>(topk_ids[i]);
    if (e >= 0 && e < num_experts) {
      const int32_t pos = atomicAdd(&s_cursors[e], 1);
      route_ids[pos] = i;
    }
  }

  __syncthreads();
  device::PDLTriggerSecondary<kUsePDL>();
}

// ---------------------------------------------------------------------------
// 2. Persistent Fused Gate + Up + SiTU MXFP4 Decode GEMV
// ---------------------------------------------------------------------------
template <bool kHasLinearBeta, bool kUsePDL>
__global__ __launch_bounds__(kGemvThreads, 4) void marlin_mxfp4_gemv_gate_up_situ_kernel(
    const bf16_t* __restrict__ hidden_states,    // [M, K]
    const uint32_t* __restrict__ w1,             // [E, K/16, 2*N*2] int32
    const uint8_t* __restrict__ w1_scale,        // [E, K/32, 2*N] uint8 (E8M0)
    const int32_t* __restrict__ expert_offsets,  // [E + 1]
    const int32_t* __restrict__ active_experts,  // [E]
    const int32_t* __restrict__ route_ids,       // [M * topk]
    const int32_t* __restrict__ num_active_ptr,  // [1]
    bf16_t* __restrict__ out,                    // [M * topk, N]
    int K,
    int N,
    int topk,
    float beta,
    float inv_beta,
    float linear_beta,
    float inv_linear_beta) {
  __shared__ float s_red[kGemvWarps][kChunkM][kRedStride];
  __shared__ int32_t s_routes[kChunkM];
  __shared__ int32_t s_tokens[kChunkM];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;  // 0..7
  const int tid4 = lane & 3;       // 0..3

  const int n_tiles_half = N >> 6;  // N / 64
  const int n_tiles_total = n_tiles_half << 1;
  const int k_tiles = K >> 4;     // K / 16
  const int num_groups = K >> 5;  // K / 32
  const int64_t w_expert_stride_i4 = static_cast<int64_t>(k_tiles) * n_tiles_total * 32;
  const int64_t s_expert_stride_u2 = static_cast<int64_t>(num_groups) * (2 * N / 8);
  const int64_t s_group_stride_u2 = 2 * N / 8;

  const int4* w1_i4 = reinterpret_cast<const int4*>(w1);
  const uint2* s1_u2 = reinterpret_cast<const uint2*>(w1_scale);

  device::PDLWaitPrimary<kUsePDL>();

  const int num_active = num_active_ptr[0];
  const int total_work = num_active * n_tiles_half;

  for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
    const int act_idx = work / n_tiles_half;
    const int n_tile_g = work - act_idx * n_tiles_half;
    const int n_tile_u = n_tile_g + n_tiles_half;
    const int expert_id = active_experts[act_idx];
    const int r_start = expert_offsets[expert_id];
    const int r_end = expert_offsets[expert_id + 1];
    const int m_e = r_end - r_start;

    const int4* w_exp_base = w1_i4 + static_cast<int64_t>(expert_id) * w_expert_stride_i4;
    const uint2* s_exp_base = s1_u2 + static_cast<int64_t>(expert_id) * s_expert_stride_u2;

    for (int m_off = 0; m_off < m_e; m_off += kChunkM) {
      const int m_chunk = (m_e - m_off < kChunkM) ? (m_e - m_off) : kChunkM;
      if (tid < m_chunk) {
        const int32_t r = route_ids[r_start + m_off + tid];
        s_routes[tid] = r;
        s_tokens[tid] = r / topk;
      }
      __syncthreads();

      const int32_t tok0 = (group_id < m_chunk) ? s_tokens[group_id] : -1;
      const int32_t tok1 = (group_id + 8 < m_chunk) ? s_tokens[group_id + 8] : -1;
      const bf16_t* a_row0 = (tok0 >= 0) ? (hidden_states + static_cast<int64_t>(tok0) * K) : nullptr;
      const bf16_t* a_row1 = (tok1 >= 0) ? (hidden_states + static_cast<int64_t>(tok1) * K) : nullptr;

      float g_acc[8][4];
      float u_acc[8][4];
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        g_acc[c][0] = 0.0f;
        g_acc[c][1] = 0.0f;
        g_acc[c][2] = 0.0f;
        g_acc[c][3] = 0.0f;
        u_acc[c][0] = 0.0f;
        u_acc[c][1] = 0.0f;
        u_acc[c][2] = 0.0f;
        u_acc[c][3] = 0.0f;
      }

      for (int g = warp_id; g < num_groups; g += kGemvWarps) {
        const uint2 sg_pair = __ldg(s_exp_base + static_cast<int64_t>(g) * s_group_stride_u2 + n_tile_g * 8 + group_id);
        const uint2 su_pair = __ldg(s_exp_base + static_cast<int64_t>(g) * s_group_stride_u2 + n_tile_u * 8 + group_id);

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int k_tile = (g << 1) + sub;
          const int k_base = k_tile << 4;

          uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
          if (a_row0 != nullptr) {
            a0 = *reinterpret_cast<const uint32_t*>(a_row0 + k_base + (tid4 << 1));
            a2 = *reinterpret_cast<const uint32_t*>(a_row0 + k_base + (tid4 << 1) + 8);
          }
          if (a_row1 != nullptr) {
            a1 = *reinterpret_cast<const uint32_t*>(a_row1 + k_base + (tid4 << 1));
            a3 = *reinterpret_cast<const uint32_t*>(a_row1 + k_base + (tid4 << 1) + 8);
          }

          const int4 wg4 = __ldg(w_exp_base + (static_cast<int64_t>(k_tile) * n_tiles_total + n_tile_g) * 32 + lane);
          const int4 wu4 = __ldg(w_exp_base + (static_cast<int64_t>(k_tile) * n_tiles_total + n_tile_u) * 32 + lane);
          const uint32_t wg_arr[4] = {
              static_cast<uint32_t>(wg4.x),
              static_cast<uint32_t>(wg4.y),
              static_cast<uint32_t>(wg4.z),
              static_cast<uint32_t>(wg4.w),
          };
          const uint32_t wu_arr[4] = {
              static_cast<uint32_t>(wu4.x),
              static_cast<uint32_t>(wu4.y),
              static_cast<uint32_t>(wu4.z),
              static_cast<uint32_t>(wu4.w),
          };

#pragma unroll
          for (int w = 0; w < 4; ++w) {
            const uint32_t sg_w = (w < 2) ? sg_pair.x : sg_pair.y;
            const uint32_t su_w = (w < 2) ? su_pair.x : su_pair.y;
            const int sh = (w & 1) << 3;
            uint32_t b0, b1;
            dequant_mxfp4_4(wg_arr[w] << 8, e8m0_byte_to_bf16x2(sg_w >> sh), b0, b1);
            mma_m16n8k16_bf16(
                g_acc[2 * w + 0][0],
                g_acc[2 * w + 0][1],
                g_acc[2 * w + 0][2],
                g_acc[2 * w + 0][3],
                a0,
                a1,
                a2,
                a3,
                b0,
                b1);
            dequant_mxfp4_4(wg_arr[w], e8m0_byte_to_bf16x2(sg_w >> (sh + 16)), b0, b1);
            mma_m16n8k16_bf16(
                g_acc[2 * w + 1][0],
                g_acc[2 * w + 1][1],
                g_acc[2 * w + 1][2],
                g_acc[2 * w + 1][3],
                a0,
                a1,
                a2,
                a3,
                b0,
                b1);

            dequant_mxfp4_4(wu_arr[w] << 8, e8m0_byte_to_bf16x2(su_w >> sh), b0, b1);
            mma_m16n8k16_bf16(
                u_acc[2 * w + 0][0],
                u_acc[2 * w + 0][1],
                u_acc[2 * w + 0][2],
                u_acc[2 * w + 0][3],
                a0,
                a1,
                a2,
                a3,
                b0,
                b1);
            dequant_mxfp4_4(wu_arr[w], e8m0_byte_to_bf16x2(su_w >> (sh + 16)), b0, b1);
            mma_m16n8k16_bf16(
                u_acc[2 * w + 1][0],
                u_acc[2 * w + 1][1],
                u_acc[2 * w + 1][2],
                u_acc[2 * w + 1][3],
                a0,
                a1,
                a2,
                a3,
                b0,
                b1);
          }
        }
      }

      // Reduce gate across warps into per-thread registers (max 8 elements/thread).
      if (group_id < m_chunk) {
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          s_red[warp_id][group_id][c * 8 + tid4 * 2 + 0] = g_acc[c][0];
          s_red[warp_id][group_id][c * 8 + tid4 * 2 + 1] = g_acc[c][1];
        }
      }
      if (group_id + 8 < m_chunk) {
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          s_red[warp_id][group_id + 8][c * 8 + tid4 * 2 + 0] = g_acc[c][2];
          s_red[warp_id][group_id + 8][c * 8 + tid4 * 2 + 1] = g_acc[c][3];
        }
      }
      __syncthreads();

      const int total_elems = m_chunk * kTileN;
      float g_vals[8];
#pragma unroll
      for (int iter = 0; iter < 8; ++iter) {
        const int idx = iter * kGemvThreads + tid;
        if (idx < total_elems) {
          const int m = idx >> 6;
          const int col = idx & 63;
          g_vals[iter] = s_red[0][m][col] + s_red[1][m][col] + s_red[2][m][col] + s_red[3][m][col];
        }
      }
      __syncthreads();

      // Reduce up across warps, apply fused FP32 SiTU, and store directly to cache2.
      if (group_id < m_chunk) {
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          s_red[warp_id][group_id][c * 8 + tid4 * 2 + 0] = u_acc[c][0];
          s_red[warp_id][group_id][c * 8 + tid4 * 2 + 1] = u_acc[c][1];
        }
      }
      if (group_id + 8 < m_chunk) {
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          s_red[warp_id][group_id + 8][c * 8 + tid4 * 2 + 0] = u_acc[c][2];
          s_red[warp_id][group_id + 8][c * 8 + tid4 * 2 + 1] = u_acc[c][3];
        }
      }
      __syncthreads();

      const int n_col_base = n_tile_g << 6;
#pragma unroll
      for (int iter = 0; iter < 8; ++iter) {
        const int idx = iter * kGemvThreads + tid;
        if (idx < total_elems) {
          const int m = idx >> 6;
          const int col = idx & 63;
          const float u_val = s_red[0][m][col] + s_red[1][m][col] + s_red[2][m][col] + s_red[3][m][col];
          const float y =
              situ_activate_fp32<kHasLinearBeta>(g_vals[iter], u_val, beta, inv_beta, linear_beta, inv_linear_beta);
          const int64_t r = static_cast<int64_t>(s_routes[m]);
          out[r * N + n_col_base + col] = __float2bfloat16(y);
        }
      }
      __syncthreads();
    }
  }

  device::PDLTriggerSecondary<kUsePDL>();
}

// ---------------------------------------------------------------------------
// 3. Persistent Down MXFP4 Decode GEMV + Fused topk_weights Multiply
// ---------------------------------------------------------------------------
template <bool kUsePDL>
__global__ __launch_bounds__(kGemvThreads, 4) void marlin_mxfp4_gemv_down_kernel(
    const bf16_t* __restrict__ cache2,           // [M * topk, N]
    const uint32_t* __restrict__ w2,             // [E, N/16, K*2] int32
    const uint8_t* __restrict__ w2_scale,        // [E, N/32, K] uint8 (E8M0)
    const float* __restrict__ topk_weights,      // [M * topk] fp32
    const int32_t* __restrict__ expert_offsets,  // [E + 1]
    const int32_t* __restrict__ active_experts,  // [E]
    const int32_t* __restrict__ route_ids,       // [M * topk]
    const int32_t* __restrict__ num_active_ptr,  // [1]
    bf16_t* __restrict__ out,                    // [M * topk, K]
    int N,
    int K) {
  __shared__ float s_red[kGemvWarps][kChunkM][kRedStride];
  __shared__ int32_t s_routes[kChunkM];
  __shared__ float s_weights[kChunkM];

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int group_id = lane >> 2;  // 0..7
  const int tid4 = lane & 3;       // 0..3

  const int n_tiles_down = K >> 6;  // K / 64
  const int k_tiles = N >> 4;       // N / 16
  const int num_groups = N >> 5;    // N / 32
  const int64_t w_expert_stride_i4 = static_cast<int64_t>(k_tiles) * n_tiles_down * 32;
  const int64_t s_expert_stride_u2 = static_cast<int64_t>(num_groups) * (K / 8);
  const int64_t s_group_stride_u2 = K / 8;

  const int4* w2_i4 = reinterpret_cast<const int4*>(w2);
  const uint2* s2_u2 = reinterpret_cast<const uint2*>(w2_scale);

  device::PDLWaitPrimary<kUsePDL>();

  const int num_active = num_active_ptr[0];
  const int total_work = num_active * n_tiles_down;

  for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
    const int act_idx = work / n_tiles_down;
    const int n_tile = work - act_idx * n_tiles_down;
    const int expert_id = active_experts[act_idx];
    const int r_start = expert_offsets[expert_id];
    const int r_end = expert_offsets[expert_id + 1];
    const int m_e = r_end - r_start;

    const int4* w_exp_base = w2_i4 + static_cast<int64_t>(expert_id) * w_expert_stride_i4;
    const uint2* s_exp_base = s2_u2 + static_cast<int64_t>(expert_id) * s_expert_stride_u2;

    for (int m_off = 0; m_off < m_e; m_off += kChunkM) {
      const int m_chunk = (m_e - m_off < kChunkM) ? (m_e - m_off) : kChunkM;
      if (tid < m_chunk) {
        const int32_t r = route_ids[r_start + m_off + tid];
        s_routes[tid] = r;
        s_weights[tid] = topk_weights[r];
      }
      __syncthreads();

      const int32_t r0 = (group_id < m_chunk) ? s_routes[group_id] : -1;
      const int32_t r1 = (group_id + 8 < m_chunk) ? s_routes[group_id + 8] : -1;
      const bf16_t* a_row0 = (r0 >= 0) ? (cache2 + static_cast<int64_t>(r0) * N) : nullptr;
      const bf16_t* a_row1 = (r1 >= 0) ? (cache2 + static_cast<int64_t>(r1) * N) : nullptr;

      float acc[8][4];
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        acc[c][0] = 0.0f;
        acc[c][1] = 0.0f;
        acc[c][2] = 0.0f;
        acc[c][3] = 0.0f;
      }

      for (int g = warp_id; g < num_groups; g += kGemvWarps) {
        const uint2 s_pair = __ldg(s_exp_base + static_cast<int64_t>(g) * s_group_stride_u2 + n_tile * 8 + group_id);

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int k_tile = (g << 1) + sub;
          const int k_base = k_tile << 4;

          uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
          if (a_row0 != nullptr) {
            a0 = *reinterpret_cast<const uint32_t*>(a_row0 + k_base + (tid4 << 1));
            a2 = *reinterpret_cast<const uint32_t*>(a_row0 + k_base + (tid4 << 1) + 8);
          }
          if (a_row1 != nullptr) {
            a1 = *reinterpret_cast<const uint32_t*>(a_row1 + k_base + (tid4 << 1));
            a3 = *reinterpret_cast<const uint32_t*>(a_row1 + k_base + (tid4 << 1) + 8);
          }

          const int4 w4 = __ldg(w_exp_base + (static_cast<int64_t>(k_tile) * n_tiles_down + n_tile) * 32 + lane);
          const uint32_t w_arr[4] = {
              static_cast<uint32_t>(w4.x),
              static_cast<uint32_t>(w4.y),
              static_cast<uint32_t>(w4.z),
              static_cast<uint32_t>(w4.w),
          };

#pragma unroll
          for (int w = 0; w < 4; ++w) {
            const uint32_t sw = (w < 2) ? s_pair.x : s_pair.y;
            const int sh = (w & 1) << 3;
            uint32_t b0, b1;
            dequant_mxfp4_4(w_arr[w] << 8, e8m0_byte_to_bf16x2(sw >> sh), b0, b1);
            mma_m16n8k16_bf16(
                acc[2 * w + 0][0], acc[2 * w + 0][1], acc[2 * w + 0][2], acc[2 * w + 0][3], a0, a1, a2, a3, b0, b1);
            dequant_mxfp4_4(w_arr[w], e8m0_byte_to_bf16x2(sw >> (sh + 16)), b0, b1);
            mma_m16n8k16_bf16(
                acc[2 * w + 1][0], acc[2 * w + 1][1], acc[2 * w + 1][2], acc[2 * w + 1][3], a0, a1, a2, a3, b0, b1);
          }
        }
      }

      if (group_id < m_chunk) {
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          s_red[warp_id][group_id][c * 8 + tid4 * 2 + 0] = acc[c][0];
          s_red[warp_id][group_id][c * 8 + tid4 * 2 + 1] = acc[c][1];
        }
      }
      if (group_id + 8 < m_chunk) {
#pragma unroll
        for (int c = 0; c < 8; ++c) {
          s_red[warp_id][group_id + 8][c * 8 + tid4 * 2 + 0] = acc[c][2];
          s_red[warp_id][group_id + 8][c * 8 + tid4 * 2 + 1] = acc[c][3];
        }
      }
      __syncthreads();

      const int total_elems = m_chunk * kTileN;
      const int n_col_base = n_tile << 6;
#pragma unroll
      for (int iter = 0; iter < 8; ++iter) {
        const int idx = iter * kGemvThreads + tid;
        if (idx < total_elems) {
          const int m = idx >> 6;
          const int col = idx & 63;
          const float v = (s_red[0][m][col] + s_red[1][m][col] + s_red[2][m][col] + s_red[3][m][col]) * s_weights[m];
          const int64_t r = static_cast<int64_t>(s_routes[m]);
          out[r * K + n_col_base + col] = __float2bfloat16(v);
        }
      }
      __syncthreads();
    }
  }

  device::PDLTriggerSecondary<kUsePDL>();
}

}  // namespace marlin_mxfp4_gemv

template <bool kUsePDL>
struct MarlinMxfp4GemvKernel {
  static void run_route_i32(
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView expert_offsets,
      const tvm::ffi::TensorView active_experts,
      const tvm::ffi::TensorView route_ids,
      const tvm::ffi::TensorView num_active,
      int64_t num_experts) {
    run_route_impl<int32_t>(topk_ids, expert_offsets, active_experts, route_ids, num_active, num_experts);
  }

  static void run_route_i64(
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView expert_offsets,
      const tvm::ffi::TensorView active_experts,
      const tvm::ffi::TensorView route_ids,
      const tvm::ffi::TensorView num_active,
      int64_t num_experts) {
    run_route_impl<int64_t>(topk_ids, expert_offsets, active_experts, route_ids, num_active, num_experts);
  }

  template <typename idx_t>
  static void run_route_impl(
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView expert_offsets,
      const tvm::ffi::TensorView active_experts,
      const tvm::ffi::TensorView route_ids,
      const tvm::ffi::TensorView num_active,
      int64_t num_experts) {
    using namespace host;

    auto R = SymbolicSize{"num_routes"};
    auto E = SymbolicSize{"num_experts"};
    auto E1 = SymbolicSize{"num_experts_plus_1"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({R}).with_dtype<idx_t>().with_device(device_).verify(topk_ids);
    TensorMatcher({E1}).with_dtype<int32_t>().with_device(device_).verify(expert_offsets);
    TensorMatcher({E}).with_dtype<int32_t>().with_device(device_).verify(active_experts);
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device_).verify(route_ids);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device_).verify(num_active);

    RuntimeCheck(
        num_experts > 0 && num_experts <= marlin_mxfp4_gemv::kMaxLocalExperts,
        "marlin_mxfp4_gemv_route: num_experts out of range: ",
        num_experts);
    RuntimeCheck(E.unwrap() == num_experts && E1.unwrap() == num_experts + 1, "expert buffer size mismatch");

    LaunchKernel(dim3(1), dim3(marlin_mxfp4_gemv::kRouteThreads), device_.unwrap())
        .enable_pdl(kUsePDL)(
            marlin_mxfp4_gemv::mxfp4_gemv_route_kernel<idx_t, kUsePDL>,
            static_cast<const idx_t*>(topk_ids.data_ptr()),
            static_cast<int32_t*>(expert_offsets.data_ptr()),
            static_cast<int32_t*>(active_experts.data_ptr()),
            static_cast<int32_t*>(route_ids.data_ptr()),
            static_cast<int32_t*>(num_active.data_ptr()),
            static_cast<int>(R.unwrap()),
            static_cast<int>(num_experts));
  }

  static void run_gate_up_situ(
      const tvm::ffi::TensorView hidden_states,
      const tvm::ffi::TensorView w1,
      const tvm::ffi::TensorView w1_scale_u8,
      const tvm::ffi::TensorView expert_offsets,
      const tvm::ffi::TensorView active_experts,
      const tvm::ffi::TensorView route_ids,
      const tvm::ffi::TensorView num_active,
      const tvm::ffi::TensorView out,
      int64_t topk,
      double beta,
      double linear_beta,
      bool has_linear_beta) {
    using namespace host;

    auto M = SymbolicSize{"M"};
    auto K = SymbolicSize{"K"};
    auto E = SymbolicSize{"E"};
    auto R = SymbolicSize{"R"};
    auto N = SymbolicSize{"N"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device_).verify(hidden_states);
    TensorMatcher({R, N}).with_dtype<bf16_t>().with_device(device_).verify(out);
    TensorMatcher({E}).with_dtype<int32_t>().with_device(device_).verify(active_experts);
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device_).verify(route_ids);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device_).verify(num_active);

    const int64_t m_val = M.unwrap();
    const int64_t k_val = K.unwrap();
    const int64_t n_val = N.unwrap();
    const int64_t e_val = E.unwrap();
    if (m_val == 0) return;

    RuntimeCheck(k_val % 64 == 0 && n_val % 64 == 0, "marlin_mxfp4_gemv: K and N must be multiples of 64");
    RuntimeCheck(R.unwrap() == m_val * topk, "route count mismatch");
    TensorMatcher({e_val, k_val / 16, 4 * n_val}).with_dtype<int32_t>().with_device(device_).verify(w1);
    TensorMatcher({e_val, k_val / 32, 2 * n_val}).with_dtype<uint8_t>().with_device(device_).verify(w1_scale_u8);
    TensorMatcher({e_val + 1}).with_dtype<int32_t>().with_device(device_).verify(expert_offsets);

    const DLDevice dev = device_.unwrap();
    const uint32_t sm_count = runtime::get_sm_count(dev.device_id);
    const int64_t max_work = e_val * (n_val / 64);
    const uint32_t cap_blocks = sm_count * 4u;
    const uint32_t grid = static_cast<uint32_t>(max_work < static_cast<int64_t>(cap_blocks) ? max_work : cap_blocks);

    const float beta_f = static_cast<float>(beta);
    const float inv_beta_f = 1.0f / beta_f;
    const float lbeta_f = static_cast<float>(linear_beta);
    const float inv_lbeta_f = has_linear_beta ? (1.0f / lbeta_f) : 0.0f;

    if (has_linear_beta) {
      LaunchKernel(dim3(grid), dim3(marlin_mxfp4_gemv::kGemvThreads), dev)
          .enable_pdl(kUsePDL)(
              marlin_mxfp4_gemv::marlin_mxfp4_gemv_gate_up_situ_kernel<true, kUsePDL>,
              static_cast<const bf16_t*>(hidden_states.data_ptr()),
              static_cast<const uint32_t*>(w1.data_ptr()),
              static_cast<const uint8_t*>(w1_scale_u8.data_ptr()),
              static_cast<const int32_t*>(expert_offsets.data_ptr()),
              static_cast<const int32_t*>(active_experts.data_ptr()),
              static_cast<const int32_t*>(route_ids.data_ptr()),
              static_cast<const int32_t*>(num_active.data_ptr()),
              static_cast<bf16_t*>(out.data_ptr()),
              static_cast<int>(k_val),
              static_cast<int>(n_val),
              static_cast<int>(topk),
              beta_f,
              inv_beta_f,
              lbeta_f,
              inv_lbeta_f);
    } else {
      LaunchKernel(dim3(grid), dim3(marlin_mxfp4_gemv::kGemvThreads), dev)
          .enable_pdl(kUsePDL)(
              marlin_mxfp4_gemv::marlin_mxfp4_gemv_gate_up_situ_kernel<false, kUsePDL>,
              static_cast<const bf16_t*>(hidden_states.data_ptr()),
              static_cast<const uint32_t*>(w1.data_ptr()),
              static_cast<const uint8_t*>(w1_scale_u8.data_ptr()),
              static_cast<const int32_t*>(expert_offsets.data_ptr()),
              static_cast<const int32_t*>(active_experts.data_ptr()),
              static_cast<const int32_t*>(route_ids.data_ptr()),
              static_cast<const int32_t*>(num_active.data_ptr()),
              static_cast<bf16_t*>(out.data_ptr()),
              static_cast<int>(k_val),
              static_cast<int>(n_val),
              static_cast<int>(topk),
              beta_f,
              inv_beta_f,
              lbeta_f,
              inv_lbeta_f);
    }
  }

  static void run_down(
      const tvm::ffi::TensorView cache2,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView w2_scale_u8,
      const tvm::ffi::TensorView topk_weights,
      const tvm::ffi::TensorView expert_offsets,
      const tvm::ffi::TensorView active_experts,
      const tvm::ffi::TensorView route_ids,
      const tvm::ffi::TensorView num_active,
      const tvm::ffi::TensorView out) {
    using namespace host;

    auto R = SymbolicSize{"R"};
    auto N = SymbolicSize{"N"};
    auto K = SymbolicSize{"K"};
    auto E = SymbolicSize{"E"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({R, N}).with_dtype<bf16_t>().with_device(device_).verify(cache2);
    TensorMatcher({R, K}).with_dtype<bf16_t>().with_device(device_).verify(out);
    TensorMatcher({R}).with_dtype<fp32_t>().with_device(device_).verify(topk_weights);
    TensorMatcher({E}).with_dtype<int32_t>().with_device(device_).verify(active_experts);
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device_).verify(route_ids);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device_).verify(num_active);

    const int64_t r_val = R.unwrap();
    const int64_t n_val = N.unwrap();
    const int64_t k_val = K.unwrap();
    const int64_t e_val = E.unwrap();
    if (r_val == 0) return;

    RuntimeCheck(n_val % 64 == 0 && k_val % 64 == 0, "marlin_mxfp4_gemv_down: N and K must be multiples of 64");
    TensorMatcher({e_val, n_val / 16, 2 * k_val}).with_dtype<int32_t>().with_device(device_).verify(w2);
    TensorMatcher({e_val, n_val / 32, k_val}).with_dtype<uint8_t>().with_device(device_).verify(w2_scale_u8);
    TensorMatcher({e_val + 1}).with_dtype<int32_t>().with_device(device_).verify(expert_offsets);

    const DLDevice dev = device_.unwrap();
    const uint32_t sm_count = runtime::get_sm_count(dev.device_id);
    const int64_t max_work = e_val * (k_val / 64);
    const uint32_t cap_blocks = sm_count * 4u;
    const uint32_t grid = static_cast<uint32_t>(max_work < static_cast<int64_t>(cap_blocks) ? max_work : cap_blocks);

    LaunchKernel(dim3(grid), dim3(marlin_mxfp4_gemv::kGemvThreads), dev)
        .enable_pdl(kUsePDL)(
            marlin_mxfp4_gemv::marlin_mxfp4_gemv_down_kernel<kUsePDL>,
            static_cast<const bf16_t*>(cache2.data_ptr()),
            static_cast<const uint32_t*>(w2.data_ptr()),
            static_cast<const uint8_t*>(w2_scale_u8.data_ptr()),
            static_cast<const fp32_t*>(topk_weights.data_ptr()),
            static_cast<const int32_t*>(expert_offsets.data_ptr()),
            static_cast<const int32_t*>(active_experts.data_ptr()),
            static_cast<const int32_t*>(route_ids.data_ptr()),
            static_cast<const int32_t*>(num_active.data_ptr()),
            static_cast<bf16_t*>(out.data_ptr()),
            static_cast<int>(n_val),
            static_cast<int>(k_val));
  }
};

}  // namespace sglang
