// SPDX-License-Identifier: Apache-2.0
// ClusterVSA for SM120. H3 supplies per-query KV lists and places the dense
// prefix first, so neither rebuilding a block mask nor sorting work is needed.
// A cluster partitions a long prefix row across four CTAs. Video rows use
// independent CTAs, splitting the KV columns across warp pairs for short Q.
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/mma.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace sglang::vsa_sm120 {

constexpr int D_HEAD = 128;
constexpr int kTileBytes = 64 * D_HEAD * sizeof(__nv_bfloat16);
// After the final PV, the two BF16 tiles hold the FP32 partial output.
constexpr int kStatsOffset = 2 * kTileBytes;
constexpr float kScale = 0x1.0527dcp-3f;  // log2(e) / sqrt(128)

struct Params {
  const int32_t* __restrict__ indices;
  const int32_t* __restrict__ counts;
  const int32_t* __restrict__ sizes;
  __nv_bfloat16* out;
  int32_t blocks;
  int32_t width;
};

namespace ptx = device::ptx;

SGL_DEVICE float2 ld_cluster_v2_f32(uint32_t peer_addr) {
  float2 v;
  asm volatile("ld.shared::cluster.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "r"(peer_addr));
  return v;
}

SGL_DEVICE float4 ld_cluster_v4_f32(uint32_t peer_addr) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "r"(peer_addr));
  return v;
}

SGL_DEVICE void load_tile(uint32_t dst, const CUtensorMap* __restrict__ map, uint32_t barrier, int32_t row) {
  ptx::mbar_arrive_expect_tx(barrier, kTileBytes);
  ptx::cp_async_bulk_tensor_2d(dst, map, 0, row, barrier);
  ptx::cp_async_bulk_tensor_2d(dst + kTileBytes / 2, map, 64, row, barrier);
}

SGL_DEVICE uint32_t sw128_64x128_addr(uint32_t base_u32, int32_t row, int col) {
  const int kb = col >> 6;
  const int kk = col & 63;
  const int sw_kk = kk ^ ((row & 7) << 3);
  return base_u32 + static_cast<uint32_t>((kb << 13) + (row << 7) + (sw_kk << 1));
}

SGL_DEVICE void load_a_sw128(uint32_t base_u32, int row_base, int col_base, int lane, uint32_t (&a)[4]) {
  const int matrix = lane >> 3;
  const int32_t row = row_base + (lane & 7) + (matrix & 1) * 8;
  const int col = col_base + (matrix >> 1) * 8;
  const uint32_t addr = sw128_64x128_addr(base_u32, row, col);
  ptx::ldmatrix_x4(addr, a);
}

SGL_DEVICE void load_v_transposed(uint32_t addr, uint32_t (&b)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3])
               : "r"(addr)
               : "memory");
}

SGL_DEVICE uint32_t k_pair_addr(uint32_t base, int kk, int n) {
  return (base ^ ((kk & 3) * 32u)) + static_cast<uint32_t>(kk / 4) * 8192u + static_cast<uint32_t>(n) * 1024u;
}

SGL_DEVICE uint32_t v_pair_addr(uint32_t base, int kk, int n) {
  return (base ^ ((n & 7) * 16u)) + static_cast<uint32_t>(n / 8) * 8192u + static_cast<uint32_t>(kk) * 2048u;
}

SGL_DEVICE float exp2f_ftz(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

SGL_DEVICE float fast_rcp_f32(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  r = __fmaf_rn(r, __fmaf_rn(-x, r, 1.0f), r);
  return r;
}

SGL_DEVICE uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}

SGL_DEVICE void mul_f32x2_inplace(float& x0, float& x1, float alpha) {
  asm("{\n\t.reg .b64 vx, va, vr;\n\t"
      "mov.b64 vx, {%0, %1};\n\tmov.b64 va, {%2, %2};\n\t"
      "mul.f32x2 vr, vx, va;\n\tmov.b64 {%0, %1}, vr;\n\t}\n"
      : "+f"(x0), "+f"(x1)
      : "f"(alpha));
}

SGL_DEVICE float row_max4(float x) {
  x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1, 4));
  return fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2, 4));
}

SGL_DEVICE float row_sum4(float x) {
  x += __shfl_xor_sync(0xffffffffu, x, 1, 4);
  return x + __shfl_xor_sync(0xffffffffu, x, 2, 4);
}

SGL_DEVICE void store_unnorm_part_swizzled(
    uint8_t* smem_raw,
    float2* my_md,
    int base_r,
    int valid_rows_from_base,
    int lane,
    const float (&output_acc)[16][4],
    float max0,
    float max1,
    float denom0,
    float denom1) {
  const int g = lane >> 2;
  const int t_sub = lane & 3;
  const int r0 = base_r + g;
  const int r1 = r0 + 8;
  float2* part_f2 = reinterpret_cast<float2*>(smem_raw);

  if (g < valid_rows_from_base && denom0 > 0.0f && max0 > -INFINITY) {
    if (t_sub == 0) my_md[r0] = make_float2(max0 * kScale, denom0);
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      const int c4_sw = ((n << 1) + (t_sub >> 1)) ^ (r0 & 7);
      part_f2[(r0 * 32 + c4_sw) * 2 + (t_sub & 1)] = make_float2(output_acc[n][0], output_acc[n][1]);
    }
  } else {
    if (t_sub == 0) my_md[r0] = make_float2(-INFINITY, 0.0f);
  }

  if ((g + 8) < valid_rows_from_base && denom1 > 0.0f && max1 > -INFINITY) {
    if (t_sub == 0) my_md[r1] = make_float2(max1 * kScale, denom1);
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      const int c4_sw = ((n << 1) + (t_sub >> 1)) ^ (r1 & 7);
      part_f2[(r1 * 32 + c4_sw) * 2 + (t_sub & 1)] = make_float2(output_acc[n][2], output_acc[n][3]);
    }
  } else {
    if (t_sub == 0) my_md[r1] = make_float2(-INFINITY, 0.0f);
  }
}

SGL_DEVICE void store_slab_bf16_epilogue(
    __nv_bfloat16* g_out_base,
    int slab_row_off,
    int32_t n_q_total,
    int lane,
    const float (&output_acc)[16][4],
    float denom0,
    float denom1) {
  const int g = lane >> 2;
  const int t_sub = lane & 3;
  const int r0 = slab_row_off + g;
  const int r1 = r0 + 8;

  uint32_t* dst0 = reinterpret_cast<uint32_t*>(g_out_base + static_cast<size_t>(r0) * D_HEAD);
  if (r0 < n_q_total) {
    const float inv_d0 = (denom0 > 0.0f) ? fast_rcp_f32(denom0) : 0.0f;
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      dst0[n * 4 + t_sub] = pack_bf16x2(output_acc[n][0] * inv_d0, output_acc[n][1] * inv_d0);
    }
  } else {
#pragma unroll
    for (int n = 0; n < 16; ++n)
      dst0[n * 4 + t_sub] = 0u;
  }

  uint32_t* dst1 = reinterpret_cast<uint32_t*>(g_out_base + static_cast<size_t>(r1) * D_HEAD);
  if (r1 < n_q_total) {
    const float inv_d1 = (denom1 > 0.0f) ? fast_rcp_f32(denom1) : 0.0f;
#pragma unroll
    for (int n = 0; n < 16; ++n) {
      dst1[n * 4 + t_sub] = pack_bf16x2(output_acc[n][2] * inv_d1, output_acc[n][3] * inv_d1);
    }
  } else {
#pragma unroll
    for (int n = 0; n < 16; ++n)
      dst1[n * 4 + t_sub] = 0u;
  }
}

// Rescale unnormalized partial outputs to the global softmax maximum.
// Each CTA writes a disjoint subset of the merged rows.
template <int CLUSTER_K>
__device__ __noinline__ void merge_cluster(uint32_t sK_u32, int32_t n_q, int32_t q_row0, __nv_bfloat16* out) {
  static_assert(CLUSTER_K > 0 && 64 % (4 * CLUSTER_K) == 0);
  constexpr int ROWS_PER_CTA = 64 / CLUSTER_K;
  constexpr int ROWS_PER_WARP = ROWS_PER_CTA / 4;
  const int warp = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31u);
  const uint32_t cta_rank = ptx::cluster_ctarank();

  uint32_t peer_part_base[CLUSTER_K];
  uint32_t peer_md_base[CLUSTER_K];
#pragma unroll
  for (int kk = 0; kk < CLUSTER_K; ++kk) {
    const uint32_t p = (cta_rank + static_cast<uint32_t>(kk)) % static_cast<uint32_t>(CLUSTER_K);
    peer_part_base[kk] = ptx::mapa_shared(sK_u32, p);
    peer_md_base[kk] = ptx::mapa_shared(sK_u32 + static_cast<uint32_t>(kStatsOffset), p);
  }

  const int cta_row_base = static_cast<int>(cta_rank) * ROWS_PER_CTA;
#pragma unroll
  for (int rw = 0; rw < ROWS_PER_WARP; ++rw) {
    const int r = cta_row_base + warp * ROWS_PER_WARP + rw;
    uint2* dst_u2 = reinterpret_cast<uint2*>(out + static_cast<size_t>(q_row0 + r) * D_HEAD);
    if (r < n_q) {
      float2 mds[CLUSTER_K];
      float m_glob = -INFINITY;
#pragma unroll
      for (int kk = 0; kk < CLUSTER_K; ++kk) {
        mds[kk] = ld_cluster_v2_f32(peer_md_base[kk] + static_cast<uint32_t>(r * sizeof(float2)));
        if (mds[kk].y > 0.0f) m_glob = fmaxf(m_glob, mds[kk].x);
      }
      float scales[CLUSTER_K];
      float denom_glob = 0.0f;
      if (m_glob > -INFINITY) {
#pragma unroll
        for (int kk = 0; kk < CLUSTER_K; ++kk) {
          scales[kk] = (mds[kk].y > 0.0f && mds[kk].x > -INFINITY) ? exp2f_ftz(mds[kk].x - m_glob) : 0.0f;
          denom_glob = __fmaf_rn(mds[kk].y, scales[kk], denom_glob);
        }
      }
      const float inv_d = (denom_glob > 0.0f) ? fast_rcp_f32(denom_glob) : 0.0f;
      float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
      if (inv_d > 0.0f) {
        const uint32_t byte_off = static_cast<uint32_t>((r * 32 + (lane ^ (r & 7))) * sizeof(float4));
#pragma unroll
        for (int kk = 0; kk < CLUSTER_K; ++kk) {
          const float w_k = scales[kk] * inv_d;
          if (w_k > 0.0f) {
            const float4 v = ld_cluster_v4_f32(peer_part_base[kk] + byte_off);
            acc0 = __fmaf_rn(w_k, v.x, acc0);
            acc1 = __fmaf_rn(w_k, v.y, acc1);
            acc2 = __fmaf_rn(w_k, v.z, acc2);
            acc3 = __fmaf_rn(w_k, v.w, acc3);
          }
        }
      }
      uint2 pk;
      pk.x = pack_bf16x2(acc0, acc1);
      pk.y = pack_bf16x2(acc2, acc3);
      dst_u2[lane] = pk;
    } else {
      dst_u2[lane] = make_uint2(0u, 0u);
    }
  }
}

// For <=32 queries, warps 0/1 and 2/3 compute the same query slabs over
// opposite halves of each KV tile. Merge the two halves in shared memory.
SGL_DEVICE void merge_halves(
    uint8_t* smem_raw,
    __nv_bfloat16* g_out,
    int32_t n_q,
    const float (&output_acc)[16][4],
    float max0,
    float max1,
    float denom0,
    float denom1) {
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int g = lane >> 2;
  const int t_sub = lane & 3;
  const int local_slab = warp & 1;
  const int kv_half = warp >> 1;
  const int valid_in_slab = min(16, max(0, n_q - local_slab * 16));
  float2* sub_md = reinterpret_cast<float2*>(smem_raw + 32 * 128 * sizeof(float));
  if (kv_half == 1) {
    store_unnorm_part_swizzled(
        smem_raw, sub_md, local_slab * 16, valid_in_slab, lane, output_acc, max0, max1, denom0, denom1);
  }
  __syncthreads();

  if (kv_half == 0) {
    const float2* part_f2 = reinterpret_cast<const float2*>(smem_raw);
#pragma unroll
    for (int half_r = 0; half_r < 2; ++half_r) {
      const int r = local_slab * 16 + g + half_r * 8;
      uint32_t* dst = reinterpret_cast<uint32_t*>(g_out + static_cast<size_t>(r) * D_HEAD);
      if (r < n_q) {
        const float m0_s = (denom0 > 0.0f && max0 > -INFINITY) ? (max0 * kScale) : -INFINITY;
        const float m1_s = (denom1 > 0.0f && max1 > -INFINITY) ? (max1 * kScale) : -INFINITY;
        const float my_ms = (half_r == 0) ? m0_s : m1_s;
        const float my_dn = (half_r == 0) ? denom0 : denom1;
        const float2 md1 = sub_md[r];
        float m_glob = (my_dn > 0.0f) ? my_ms : -INFINITY;
        if (md1.y > 0.0f) m_glob = fmaxf(m_glob, md1.x);

        float sc0 = 0.0f, sc1 = 0.0f;
        float d_glob = 0.0f;
        if (m_glob > -INFINITY) {
          if (my_dn > 0.0f && my_ms > -INFINITY) {
            sc0 = exp2f_ftz(my_ms - m_glob);
            d_glob += my_dn * sc0;
          }
          if (md1.y > 0.0f && md1.x > -INFINITY) {
            sc1 = exp2f_ftz(md1.x - m_glob);
            d_glob += md1.y * sc1;
          }
        }
        const float inv_d = (d_glob > 0.0f) ? fast_rcp_f32(d_glob) : 0.0f;
        const float w0 = sc0 * inv_d, w1 = sc1 * inv_d;
#pragma unroll
        for (int n = 0; n < 16; ++n) {
          float a0 = (half_r == 0 ? output_acc[n][0] : output_acc[n][2]) * w0;
          float a1 = (half_r == 0 ? output_acc[n][1] : output_acc[n][3]) * w0;
          if (w1 > 0.0f) {
            const int c4_sw = ((n << 1) + (t_sub >> 1)) ^ (r & 7);
            const float2 v = part_f2[(r * 32 + c4_sw) * 2 + (t_sub & 1)];
            a0 = __fmaf_rn(w1, v.x, a0);
            a1 = __fmaf_rn(w1, v.y, a1);
          }
          dst[n * 4 + t_sub] = pack_bf16x2(a0, a1);
        }
      } else {
#pragma unroll
        for (int n = 0; n < 16; ++n)
          dst[n * 4 + t_sub] = 0u;
      }
    }
  } else {
    uint4* z_dst = reinterpret_cast<uint4*>(g_out + (32 + local_slab * 16) * D_HEAD);
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    for (int i = lane; i < 16 * (D_HEAD / 8); i += 32)
      z_dst[i] = z4;
  }
}

template <int Parts, bool SplitColumns>
SGL_DEVICE void attention(
    const CUtensorMap* __restrict__ tmQ,
    const CUtensorMap* __restrict__ tmK,
    const CUtensorMap* __restrict__ tmV,
    const Params& p,
    int32_t row,
    int32_t n_q,
    int32_t count) {
  // Each m16n8k16 fragment covers eight columns of QK^T. A warp owns
  // either one 16 x 64 slab or half a slab for the two-way KV split.
  constexpr int kFragments = SplitColumns ? 4 : 8;
  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int lane = tid % 32;
  const int slab = SplitColumns ? warp % 2 : warp;
  const int frag_base = SplitColumns ? (warp / 2) * kFragments : 0;
  const bool warp_has_q = slab * 16 < n_q;
  const int32_t q_row0 = row * 64;
  const int32_t head_base = (row / p.blocks) * p.blocks;
  const int rank = Parts == 1 ? 0 : static_cast<int>(ptx::cluster_ctarank());
  const int32_t first = static_cast<int32_t>((static_cast<int64_t>(rank) * count) / Parts);
  const int32_t end = static_cast<int32_t>((static_cast<int64_t>(rank + 1) * count) / Parts);

  extern __shared__ __align__(128) uint8_t smem_raw[];
  const uint32_t sK_u32 = ptx::to_shared(smem_raw);
  const uint32_t sV_u32 = sK_u32 + kTileBytes;
  auto* bars = reinterpret_cast<uint64_t*>(smem_raw + kStatsOffset + (Parts == 1 ? 0 : 64 * sizeof(float2)));
  const uint32_t bar_k_u32 = ptx::to_shared(bars);
  const uint32_t bar_v_u32 = ptx::to_shared(bars + 1);

  if (tid == 0) {
    ptx::mbar_init(bars, 1);
    ptx::mbar_init(bars + 1, 1);
    ptx::fence_proxy_async_shared();
  }
  __syncthreads();
  if (tid == 0) load_tile(sK_u32, tmQ, bar_k_u32, q_row0);
  ptx::mbar_wait_parity(bar_k_u32, 0);
  uint32_t q_frag[8][4];
  if (warp_has_q) {
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      load_a_sw128(sK_u32, slab * 16, kk * 16, lane, q_frag[kk]);
    }
  }
  __syncthreads();

  float output_acc[16][4] = {};
  float max0 = -INFINITY, max1 = -INFINITY;
  float denom0 = 0.f, denom1 = 0.f;
  const uint32_t k_lane_addr = sw128_64x128_addr(sK_u32, (lane & 7) + (lane >> 4) * 8, ((lane >> 3) & 1) * 8);
  const uint32_t v_lane_addr = sw128_64x128_addr(sV_u32, lane & 15, (lane >> 4) * 8);

  const auto* keys = p.indices + static_cast<size_t>(row) * p.width;
  // Only the first count entries are initialized. A short list may give a
  // cluster rank no work; it must still take part in both cluster barriers.
  int32_t key = first < end ? keys[first] : 0;
  if (tid == 0 && first < end) {
    const int32_t key_row = (head_base + min(max(key, 0), p.blocks - 1)) * 64;
    load_tile(sK_u32, tmK, bar_k_u32, key_row);
    load_tile(sV_u32, tmV, bar_v_u32, key_row);
  }
  for (int s = first; s < end; ++s) {
    const int32_t valid_cols = static_cast<unsigned>(key) < static_cast<unsigned>(p.blocks) ? p.sizes[key] : 0;
    const int32_t next = s + 1 < end ? keys[s + 1] : 0;
    const int32_t next_row = (head_base + min(max(next, 0), p.blocks - 1)) * 64;
    const int parity = (s - first) & 1;
    ptx::mbar_wait_parity(bar_k_u32, parity ^ 1);  // Q also used the K barrier.
    float scores[kFragments][4];
    if (warp_has_q) {
#pragma unroll
      for (int n = 0; n < kFragments; ++n) {
        scores[n][0] = 0.0f;
        scores[n][1] = 0.0f;
        scores[n][2] = 0.0f;
        scores[n][3] = 0.0f;
      }
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
#pragma unroll
        for (int n = 0; n < kFragments; n += 2) {
          uint32_t b[4];
          ptx::ldmatrix_x4(k_pair_addr(k_lane_addr, kk, frag_base + n), b);
          ptx::mma_m16n8k16_bf16(scores[n], q_frag[kk], make_uint2(b[0], b[1]));
          ptx::mma_m16n8k16_bf16(scores[n + 1], q_frag[kk], make_uint2(b[2], b[3]));
        }
      }
    }
    // Overlap the next K load with softmax and PV, then the next V
    // load with QK. All warps finish reading a buffer before it is reused.
    __syncthreads();
    if (s + 1 < end && tid == 0) load_tile(sK_u32, tmK, bar_k_u32, next_row);

    if (warp_has_q) {
      float tile_max0 = -INFINITY, tile_max1 = -INFINITY;
      if (valid_cols >= 64) {
#pragma unroll
        for (int n = 0; n < kFragments; ++n) {
          tile_max0 = fmaxf(tile_max0, fmaxf(scores[n][0], scores[n][1]));
          tile_max1 = fmaxf(tile_max1, fmaxf(scores[n][2], scores[n][3]));
        }
      } else {
        const int t_sub = tid & 3;
#pragma unroll
        for (int n = 0; n < kFragments; ++n) {
          const int col = (frag_base + n) * 8 + 2 * t_sub;
          if (col >= valid_cols) {
            scores[n][0] = -INFINITY;
            scores[n][2] = -INFINITY;
          }
          if (col + 1 >= valid_cols) {
            scores[n][1] = -INFINITY;
            scores[n][3] = -INFINITY;
          }
          tile_max0 = fmaxf(tile_max0, fmaxf(scores[n][0], scores[n][1]));
          tile_max1 = fmaxf(tile_max1, fmaxf(scores[n][2], scores[n][3]));
        }
      }
      tile_max0 = row_max4(tile_max0);
      tile_max1 = row_max4(tile_max1);

      const float next_max0 = fmaxf(max0, tile_max0);
      const float next_max1 = fmaxf(max1, tile_max1);
      const float scaled_max0 = (next_max0 == -INFINITY) ? 0.0f : (next_max0 * kScale);
      const float scaled_max1 = (next_max1 == -INFINITY) ? 0.0f : (next_max1 * kScale);
      const bool rescale0 = (max0 > -INFINITY) && (next_max0 > max0);
      const bool rescale1 = (max1 > -INFINITY) && (next_max1 > max1);
      const float alpha0 = rescale0 ? exp2f_ftz(max0 * kScale - scaled_max0) : ((max0 == -INFINITY) ? 0.0f : 1.0f);
      const float alpha1 = rescale1 ? exp2f_ftz(max1 * kScale - scaled_max1) : ((max1 == -INFINITY) ? 0.0f : 1.0f);
      max0 = next_max0;
      max1 = next_max1;

      float sum0 = 0.0f, sum1 = 0.0f;
      uint32_t prob_frag[kFragments / 2][4];
#pragma unroll
      for (int n = 0; n < kFragments; ++n) {
        const float p0 = exp2f_ftz(scores[n][0] * kScale - scaled_max0);
        const float p1 = exp2f_ftz(scores[n][1] * kScale - scaled_max0);
        const float p2 = exp2f_ftz(scores[n][2] * kScale - scaled_max1);
        const float p3 = exp2f_ftz(scores[n][3] * kScale - scaled_max1);
        sum0 += p0 + p1;
        sum1 += p2 + p3;
        prob_frag[n >> 1][(n & 1) * 2 + 0] = pack_bf16x2(p0, p1);
        prob_frag[n >> 1][(n & 1) * 2 + 1] = pack_bf16x2(p2, p3);
      }
      denom0 = denom0 * alpha0 + row_sum4(sum0);
      denom1 = denom1 * alpha1 + row_sum4(sum1);

      if (__any_sync(0xffffffffu, rescale0 || rescale1)) {
        const float a0_eff = rescale0 ? alpha0 : 1.0f;
        const float a1_eff = rescale1 ? alpha1 : 1.0f;
#pragma unroll
        for (int n = 0; n < 16; ++n) {
          mul_f32x2_inplace(output_acc[n][0], output_acc[n][1], a0_eff);
          mul_f32x2_inplace(output_acc[n][2], output_acc[n][3], a1_eff);
        }
      }

      ptx::mbar_wait_parity(bar_v_u32, parity);
#pragma unroll
      for (int chunk = 0; chunk < kFragments / 2; ++chunk) {
#pragma unroll
        for (int n = 0; n < 16; n += 2) {
          uint32_t b[4];
          load_v_transposed(v_pair_addr(v_lane_addr, frag_base / 2 + chunk, n), b);
          ptx::mma_m16n8k16_bf16(output_acc[n], prob_frag[chunk], make_uint2(b[0], b[1]));
          ptx::mma_m16n8k16_bf16(output_acc[n + 1], prob_frag[chunk], make_uint2(b[2], b[3]));
        }
      }
    }
    __syncthreads();
    if (s + 1 < end && tid == 0) load_tile(sV_u32, tmV, bar_v_u32, next_row);
    key = next;
  }

  auto* out = p.out + static_cast<size_t>(q_row0) * D_HEAD;
  if constexpr (Parts > 1) {
    auto* md = reinterpret_cast<float2*>(smem_raw + kStatsOffset);
    store_unnorm_part_swizzled(
        smem_raw, md, slab * 16, min(16, max(0, n_q - slab * 16)), lane, output_acc, max0, max1, denom0, denom1);
    ptx::bar_cluster_sync();
    merge_cluster<Parts>(sK_u32, n_q, q_row0, p.out);
    ptx::bar_cluster_sync();  // All remote reads must finish before any CTA exits.
  } else if constexpr (SplitColumns) {
    merge_halves(smem_raw, out, n_q, output_acc, max0, max1, denom0, denom1);
  } else {
    store_slab_bf16_epilogue(out, slab * 16, n_q, lane, output_acc, denom0, denom1);
  }
}

template <int Parts>
__global__ void __launch_bounds__(128, 3) forward(
    const __grid_constant__ CUtensorMap q,
    const __grid_constant__ CUtensorMap k,
    const __grid_constant__ CUtensorMap v,
    Params p,
    int32_t start) {
  const int32_t qb = start + blockIdx.x / Parts;
  const int32_t row = blockIdx.y * p.blocks + qb;
  const int32_t n_q = p.sizes[qb];
  const int32_t count = min(p.counts[row], p.width);
  if (n_q <= 0 || count <= 0) {
    if (blockIdx.x % Parts == 0) {
      auto* out = reinterpret_cast<uint4*>(p.out + static_cast<size_t>(row) * 64 * D_HEAD);
      for (int i = threadIdx.x; i < 64 * D_HEAD / 8; i += blockDim.x)
        out[i] = make_uint4(0, 0, 0, 0);
    }
    return;
  }
  if constexpr (Parts == 1) {
    if (n_q <= 32) {
      attention<1, true>(&q, &k, &v, p, row, n_q, count);
      return;
    }
  }
  attention<Parts, false>(&q, &k, &v, p, row, n_q, count);
}

inline CUtensorMap tensor_map(void* data, uint64_t rows) {
  return host::tma::make_map(
      data,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      {D_HEAD, rows},
      {D_HEAD * sizeof(__nv_bfloat16)},
      {64, 64},
      {.swizzle = CU_TENSOR_MAP_SWIZZLE_128B, .l2_promotion = CU_TENSOR_MAP_L2_PROMOTION_L2_128B});
}

}  // namespace sglang::vsa_sm120

namespace sglang {

struct VsaBlockSparseSm120Kernel {
  static void
  run(tvm::ffi::TensorView q,
      tvm::ffi::TensorView k,
      tvm::ffi::TensorView v,
      tvm::ffi::TensorView indices,
      tvm::ffi::TensorView counts,
      tvm::ffi::TensorView sizes,
      tvm::ffi::TensorView out,
      int64_t num_prefix_blocks) {
    using namespace host;
    using namespace vsa_sm120;
    auto B = SymbolicSize{"batch"};
    auto H = SymbolicSize{"heads"};
    auto S = SymbolicSize{"seq_pad"};
    auto R = SymbolicSize{"rows"};
    auto N = SymbolicSize{"num_blocks"};
    auto K = SymbolicSize{"max_kv"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    // TMA loads and vectorized output stores both need 16-byte alignment.
    TensorMatcher({B, H, S, D_HEAD})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(q)
        .verify(k)
        .verify(v)
        .verify(out);
    TensorMatcher({R, K}).with_dtype<int32_t>().with_device(device).verify(indices);
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device).verify(counts);
    TensorMatcher({N}).with_dtype<int32_t>().with_device(device).verify(sizes);
    const int64_t n = N.unwrap();
    const int64_t heads = B.unwrap() * H.unwrap();
    CHECK_HOST(n > 0 && S.unwrap() == n * 64) << "expected one size per 64-token block";
    CHECK_HOST(heads > 0 && heads <= 65535 && R.unwrap() == heads * n) << "invalid batch, heads or row count";
    CHECK_HOST(R.unwrap() <= INT32_MAX / 64 && K.unwrap() <= INT32_MAX) << "tile indices exceed int32";
    CHECK_HOST(num_prefix_blocks >= 0 && num_prefix_blocks <= n) << "invalid dense prefix length";

    Params params{
        static_cast<const int32_t*>(indices.data_ptr()),
        static_cast<const int32_t*>(counts.data_ptr()),
        static_cast<const int32_t*>(sizes.data_ptr()),
        static_cast<__nv_bfloat16*>(out.data_ptr()),
        static_cast<int32_t>(n),
        static_cast<int32_t>(K.unwrap())};
    const auto rows = R.unwrap() * 64;
    const auto tq = tensor_map(q.data_ptr(), rows);
    const auto tk = tensor_map(k.data_ptr(), rows);
    const auto tv = tensor_map(v.data_ptr(), rows);

    // Amortize the cluster reduction only on long prefix queries. Both
    // launches use the caller's stream, with no shared events or scratch.
    constexpr int kClusterThreshold = 160;
    const int32_t prefix = n > kClusterThreshold ? static_cast<int32_t>(num_prefix_blocks) : 0;
    if (prefix) {
      constexpr int parts = 4;
      LaunchKernel(dim3(prefix * parts, heads), 128, device.unwrap(), kStatsOffset + 64 * sizeof(float2) + 128)
          .config({.cluster_dim = dim3(parts)})(forward<parts>, tq, tk, tv, params, 0);
    }
    if (n > prefix) {
      LaunchKernel(dim3(n - prefix, heads), 128, device.unwrap(), kStatsOffset + 128)(
          forward<1>, tq, tk, tv, params, prefix);
    }
  }
};

}  // namespace sglang
