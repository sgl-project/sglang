// Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/deepseek_v4/fp8_utils.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/vec.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>

#include <cstdint>

namespace sglang::ernie55 {

// Byte offset of (row, group) in a 128x4 SfAtom uint8 scale buffer.
__device__ __forceinline__ uint64_t sf_swizzle_128x4_offset(uint32_t row, uint32_t group, uint32_t num_groups) {
  const uint32_t r = row % 128u;
  return static_cast<uint64_t>(row / 128u) * 128u * num_groups + (group / 4u) * 512u + (r % 32u) * 16u +
         (r / 32u) * 4u + group % 4u;
}

__device__ __forceinline__ int32_t ld_acquire_i32(const int32_t* p) {
  int32_t v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ uint64_t ld_volatile_u64(const void* p) {
  uint64_t v;
  asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ ulonglong2 ld_relaxed_sys_v2(const void* p) {
  ulonglong2 v;
  asm volatile("ld.relaxed.sys.global.v2.b64 {%0, %1}, [%2];" : "=l"(v.x), "=l"(v.y) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void st_relaxed_sys_v2(void* p, ulonglong2 v) {
  asm volatile("st.relaxed.sys.global.v2.b64 [%0], {%1, %2};" ::"l"(p), "l"(v.x), "l"(v.y) : "memory");
}

__device__ __forceinline__ void st_global_v2(void* p, ulonglong2 v) {
  asm volatile("st.global.v2.b64 [%0], {%1, %2};" ::"l"(p), "l"(v.x), "l"(v.y) : "memory");
}

__device__ __forceinline__ void ldsm_x4(const void* smem_ptr, uint32_t (&reg)[4]) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(reg[0]), "=r"(reg[1]), "=r"(reg[2]), "=r"(reg[3])
               : "r"(addr));
}

__device__ __forceinline__ void ldsm_x2_trans(const void* smem_ptr, uint32_t (&reg)[2]) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(reg[0]), "=r"(reg[1])
               : "r"(addr));
}

__device__ __forceinline__ void hmma_m16n8k16_bf16(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Compile-time geometry and tile tuning for fused HCA combine push + VHA postmix.
template <uint32_t kWorldSize_, uint32_t kHeads_, uint32_t kHeadDim_, uint32_t kRopeDim_>
struct CombinePostmixConfig {
  static constexpr uint32_t kWorldSize = kWorldSize_;
  static constexpr uint32_t kHeads = kHeads_;
  static constexpr uint32_t kHeadDim = kHeadDim_;
  static constexpr uint32_t kRopeDim = kRopeDim_;
  static constexpr uint32_t kLocalHeads = kHeads / kWorldSize;
  static constexpr uint32_t kColTile = 128;
  static constexpr uint32_t kTilesPerHead = kHeadDim / kColTile;
  static constexpr uint32_t kSmemPad = 8;
  static constexpr uint32_t kThreads = 256;
  static constexpr uint32_t kChunk = 8;
  static constexpr uint32_t kWarps = 4;
  static constexpr uint32_t kHdVecs = kHeadDim / 8;
  static constexpr uint32_t kSlotRowVecs = kLocalHeads * kHdVecs;
  static constexpr uint32_t kPollItems = kLocalHeads * (kColTile / 8);
  static constexpr uint32_t kRopeTileOffset = kColTile - kRopeDim;
  static constexpr uint32_t kNtPerWarp = (kColTile / 8) / kWarps;
};

template <typename Cfg>
struct CombinePostmixParams {
  const float* __restrict__ part;
  const float* __restrict__ maxv;
  const float* __restrict__ sumv;
  const float* __restrict__ sink;
  uint8_t* push_slots[Cfg::kWorldSize];
  int64_t* epoch;
  int32_t* sync;
  const int32_t* __restrict__ el;
  const int64_t* __restrict__ pos;
  const bf16_t* __restrict__ rank_mix;
  const float* __restrict__ freqs;
  fp8_e4m3_t* __restrict__ output_q;
  uint8_t* __restrict__ output_sf;
  int64_t slot_bytes;
  uint32_t num_tokens;
  uint32_t nt;
  uint32_t kt;
  uint32_t bt;
  uint32_t rank;
  uint32_t tokens_per_req;
  uint32_t c_ratio;
  uint32_t heads_per_group;
};

// Fused HCA combine push + inverse RoPE + VHA postmix + group-32 SfAtom quant.
template <typename Cfg, bool kUsePDL, bool kHoist>
__global__ __launch_bounds__(Cfg::kThreads, 1) void combine_push_postmix_kernel(
    const __grid_constant__ CombinePostmixParams<Cfg> p) {
  using namespace device;
  static_assert(Cfg::kLocalHeads == 16, "combine_push_postmix requires 16 local heads");

  struct Smem {
    bf16_t sIn[Cfg::kHeads][Cfg::kColTile + Cfg::kSmemPad];
    bf16_t sM[Cfg::kLocalHeads][Cfg::kHeads + Cfg::kSmemPad];
    bf16_t sC[Cfg::kLocalHeads][Cfg::kColTile + Cfg::kSmemPad];
  };
  __shared__ __align__(16) Smem sm;

  const uint32_t tx = threadIdx.x;
  const uint32_t bx = blockIdx.x;
  const uint32_t nblocks = gridDim.x;
  const uint32_t global_tid = bx * blockDim.x + tx;
  const uint32_t num_vecs = p.num_tokens * Cfg::kSlotRowVecs;
  const uint32_t units = p.num_tokens * Cfg::kTilesPerHead;

  for (uint32_t v = tx; v < Cfg::kLocalHeads * Cfg::kHeads / 8; v += blockDim.x) {
    const uint32_t r = (v * 8) / Cfg::kHeads;
    const uint32_t c = (v * 8) % Cfg::kHeads;
    *reinterpret_cast<int4*>(&sm.sM[r][c]) = *reinterpret_cast<const int4*>(p.rank_mix + r * Cfg::kHeads + c);
  }
  float2 pre_cs = make_float2(1.0f, 0.0f);
  if (bx < units && (bx % Cfg::kTilesPerHead) == Cfg::kTilesPerHead - 1) {
    const uint32_t tok0 = bx / Cfg::kTilesPerHead;
    const int64_t pos0 = p.pos[tok0];
    pre_cs = *reinterpret_cast<const float2*>(p.freqs + pos0 * Cfg::kRopeDim + 2 * (tx % (Cfg::kRopeDim / 2)));
  }

  int32_t pre_el = 0;
  int64_t pre_pos = 0;
  float pre_sink = -INFINITY;
  if constexpr (kHoist) {
    if (global_tid < num_vecs) {
      const uint32_t tok0 = global_tid / Cfg::kSlotRowVecs;
      const uint32_t hl0 = (global_tid - tok0 * Cfg::kSlotRowVecs) / Cfg::kHdVecs;
      pre_el = p.el[tok0];
      pre_pos = p.pos[tok0];
      pre_sink = p.sink[hl0];
    }
  }

  {
    const uint32_t n_local_groups = Cfg::kLocalHeads / p.heads_per_group;
    const uint32_t live_rows = n_local_groups * p.num_tokens;
    const uint32_t sf_rows = ((live_rows + 127u) / 128u) * 128u;
    const uint32_t sf_cols = (p.heads_per_group * Cfg::kHeadDim) / 32u;
    const uint32_t pad_rows = sf_rows - live_rows;
    const uint32_t col_quads = sf_cols / 4u;
    const uint32_t pad_quads = pad_rows * col_quads;
    const uint32_t total_threads = nblocks * blockDim.x;
    for (uint32_t idx = global_tid; idx < pad_quads; idx += total_threads) {
      const uint32_t row = live_rows + idx / col_quads;
      const uint32_t col = (idx % col_quads) * 4u;
      *reinterpret_cast<uint32_t*>(p.output_sf + sf_swizzle_128x4_offset(row, col, sf_cols)) = 0u;
    }
  }

  PDLWaitPrimary<kUsePDL>();

  const int64_t epoch = *p.epoch;
  const int64_t phase_off = ((epoch >> 32) & 1) * p.slot_bytes * Cfg::kWorldSize;
  const int64_t my_send_off = phase_off + static_cast<int64_t>(p.rank) * p.slot_bytes;

  const uint32_t stride_vecs = nblocks * blockDim.x;
  for (uint32_t vid = global_tid; vid < num_vecs; vid += stride_vecs) {
    const bool first_iter = kHoist && (vid == global_tid);
    const uint32_t token = vid / Cfg::kSlotRowVecs;
    const uint32_t rem = vid - token * Cfg::kSlotRowVecs;
    const uint32_t hl = rem / Cfg::kHdVecs;
    const uint32_t d0 = (rem - hl * Cfg::kHdVecs) * 8;

    const int32_t el = first_iter ? pre_el : p.el[token];
    const int64_t pos = first_iter ? pre_pos : p.pos[token];
    const float sink = first_iter ? pre_sink : p.sink[hl];
    const uint32_t c128_tiles = el > 0 ? (static_cast<uint32_t>(el) + p.bt - 1) / p.bt : 0u;
    const uint32_t tend = min(p.nt, p.kt + c128_tiles);
    const bool is_late = (p.c_ratio > 0) && (static_cast<int32_t>(pos) + 1 - el * static_cast<int32_t>(p.c_ratio) <=
                                             static_cast<int32_t>(token % p.tokens_per_req));
    const uint32_t late_tile = p.kt + (el > 0 ? static_cast<uint32_t>(el - 1) / p.bt : 0u);
    const bool split_late = is_late && (late_tile < tend);
    const uint32_t merge_end = split_late ? late_tile : tend;

    float m = sink;
    float denom = 0.0f;
    for (uint32_t t0 = 0; t0 < merge_end; t0 += Cfg::kChunk) {
      float dm[Cfg::kChunk], mx[Cfg::kChunk];
#pragma unroll
      for (uint32_t i = 0; i < Cfg::kChunk; ++i) {
        const uint32_t t = t0 + i;
        if (t < merge_end) {
          const int64_t st = (static_cast<int64_t>(token) * p.nt + t) * Cfg::kLocalHeads + hl;
          dm[i] = __ldcg(p.sumv + st);
          mx[i] = __ldcg(p.maxv + st);
        } else {
          dm[i] = 0.0f;
          mx[i] = -INFINITY;
        }
      }
#pragma unroll
      for (uint32_t i = 0; i < Cfg::kChunk; ++i) {
        if (dm[i] > 0.0f && mx[i] > m) m = mx[i];
      }
    }
    const float m_safe = isinf(m) ? 0.0f : m;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (uint32_t t0 = 0; t0 < merge_end; t0 += Cfg::kChunk) {
      float dm[Cfg::kChunk], mx[Cfg::kChunk];
      float4 v0[Cfg::kChunk], v1[Cfg::kChunk];
#pragma unroll
      for (uint32_t i = 0; i < Cfg::kChunk; ++i) {
        const uint32_t t = t0 + i;
        if (t < merge_end) {
          const int64_t st = (static_cast<int64_t>(token) * p.nt + t) * Cfg::kLocalHeads + hl;
          dm[i] = __ldcg(p.sumv + st);
          mx[i] = __ldcg(p.maxv + st);
          const float* vp = p.part + st * Cfg::kHeadDim + d0;
          v0[i] = __ldcg(reinterpret_cast<const float4*>(vp));
          v1[i] = __ldcg(reinterpret_cast<const float4*>(vp + 4));
        } else {
          dm[i] = 0.0f;
          mx[i] = -INFINITY;
        }
      }
#pragma unroll
      for (uint32_t i = 0; i < Cfg::kChunk; ++i) {
        if (dm[i] > 0.0f) {
          const float f = __expf(mx[i] - m_safe);
          denom += dm[i] * f;
          acc[0] += v0[i].x * f;
          acc[1] += v0[i].y * f;
          acc[2] += v0[i].z * f;
          acc[3] += v0[i].w * f;
          acc[4] += v1[i].x * f;
          acc[5] += v1[i].y * f;
          acc[6] += v1[i].z * f;
          acc[7] += v1[i].w * f;
        }
      }
    }
    denom += __expf(sink - m_safe);

    if (split_late) {
      const int32_t want = static_cast<int32_t>(ld_volatile_u64(p.sync + 2) >> 20) + 1;
      while (ld_acquire_i32(p.sync + 8 + token) != want) {
      }
      const int64_t st = (static_cast<int64_t>(token) * p.nt + late_tile) * Cfg::kLocalHeads + hl;
      const float dl = __ldcg(p.sumv + st);
      if (dl > 0.0f) {
        const float ml = __ldcg(p.maxv + st);
        const float* vp = p.part + st * Cfg::kHeadDim + d0;
        const float4 lv0 = __ldcg(reinterpret_cast<const float4*>(vp));
        const float4 lv1 = __ldcg(reinterpret_cast<const float4*>(vp + 4));
        const float m_new = fmaxf(m_safe, ml);
        const float s_old = __expf(m_safe - m_new);
        const float s_late = __expf(ml - m_new);
        denom = denom * s_old + dl * s_late;
        acc[0] = acc[0] * s_old + lv0.x * s_late;
        acc[1] = acc[1] * s_old + lv0.y * s_late;
        acc[2] = acc[2] * s_old + lv0.z * s_late;
        acc[3] = acc[3] * s_old + lv0.w * s_late;
        acc[4] = acc[4] * s_old + lv1.x * s_late;
        acc[5] = acc[5] * s_old + lv1.y * s_late;
        acc[6] = acc[6] * s_old + lv1.z * s_late;
        acc[7] = acc[7] * s_old + lv1.w * s_late;
      }
    }

    const bool keep = (denom > 0.0f) && !isinf(sink);
    const float inv = keep ? (1.0f / denom) : 0.0f;
    uint16_t b16[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      b16[i] = __bfloat16_as_ushort(__float2bfloat16_rn(acc[i] * inv));
    }
    ulonglong2 pkt;
    pkt.x = static_cast<uint64_t>(b16[0]) | (static_cast<uint64_t>(b16[1]) << 16) |
            (static_cast<uint64_t>(b16[2]) << 32) | (static_cast<uint64_t>(b16[3]) << 48);
    pkt.y = static_cast<uint64_t>(b16[4]) | (static_cast<uint64_t>(b16[5]) << 16) |
            (static_cast<uint64_t>(b16[6]) << 32) | (static_cast<uint64_t>(b16[7]) << 48);
    if (pkt.x == 0ull) pkt.x = 0x8000ull;
    if (pkt.y == 0ull) pkt.y = 0x8000ull;

    const int64_t byte_off = my_send_off + static_cast<int64_t>(vid) * 16;
#pragma unroll
    for (uint32_t w = 0; w < Cfg::kWorldSize; ++w) {
      st_relaxed_sys_v2(p.push_slots[w] + byte_off, pkt);
    }
  }

  PDLTriggerSecondary<kUsePDL>();

  const ulonglong2 zero_pkt = make_ulonglong2(0ull, 0ull);
  uint8_t* recv_base = p.push_slots[p.rank] + phase_off;

  for (uint32_t u = bx; u < units; u += nblocks) {
    const uint32_t token = u / Cfg::kTilesPerHead;
    const uint32_t cblk = u % Cfg::kTilesPerHead;

    for (uint32_t it = tx; it < Cfg::kPollItems; it += blockDim.x) {
      const uint32_t hl = it / (Cfg::kColTile / 8);
      const uint32_t dvec_local = it % (Cfg::kColTile / 8);
      const uint32_t dvec = cblk * (Cfg::kColTile / 8) + dvec_local;
      const uint32_t vid = token * Cfg::kSlotRowVecs + hl * Cfg::kHdVecs + dvec;
      ulonglong2 pkt[Cfg::kWorldSize];
      uint32_t pending = 0;
#pragma unroll
      for (uint32_t s = 0; s < Cfg::kWorldSize; ++s) {
        const void* addr = recv_base + static_cast<int64_t>(s) * p.slot_bytes + static_cast<int64_t>(vid) * 16;
        pkt[s] = ld_relaxed_sys_v2(addr);
        if (pkt[s].x == 0ull || pkt[s].y == 0ull) pending |= (1u << s);
      }
      while (pending != 0) {
#pragma unroll
        for (uint32_t s = 0; s < Cfg::kWorldSize; ++s) {
          if (pending & (1u << s)) {
            const void* addr = recv_base + static_cast<int64_t>(s) * p.slot_bytes + static_cast<int64_t>(vid) * 16;
            pkt[s] = ld_relaxed_sys_v2(addr);
            if (pkt[s].x != 0ull && pkt[s].y != 0ull) pending &= ~(1u << s);
          }
        }
      }
#pragma unroll
      for (uint32_t s = 0; s < Cfg::kWorldSize; ++s) {
        void* addr = recv_base + static_cast<int64_t>(s) * p.slot_bytes + static_cast<int64_t>(vid) * 16;
        *reinterpret_cast<ulonglong2*>(&sm.sIn[s * Cfg::kLocalHeads + hl][dvec_local * 8]) = pkt[s];
        st_global_v2(addr, zero_pkt);
      }
    }
    __syncthreads();

    if (cblk == Cfg::kTilesPerHead - 1) {
      const float2 cs =
          (u == bx)
              ? pre_cs
              : *reinterpret_cast<const float2*>(p.freqs + p.pos[token] * Cfg::kRopeDim + 2 * (tx % (Cfg::kRopeDim / 2)));
      for (uint32_t i = tx; i < Cfg::kHeads * (Cfg::kRopeDim / 2); i += blockDim.x) {
        const uint32_t h = i / (Cfg::kRopeDim / 2);
        const uint32_t q = i % (Cfg::kRopeDim / 2);
        const uint32_t col = Cfg::kRopeTileOffset + 2 * q;
        const float xr = static_cast<float>(sm.sIn[h][col]);
        const float xi = static_cast<float>(sm.sIn[h][col + 1]);
        sm.sIn[h][col] = static_cast<bf16_t>(xr * cs.x + xi * cs.y);
        sm.sIn[h][col + 1] = static_cast<bf16_t>(xi * cs.x - xr * cs.y);
      }
      __syncthreads();
    }

    const uint32_t warp = tx / 32;
    const uint32_t lane = tx % 32;
    if (warp < Cfg::kWarps) {
      const uint32_t gr = lane / 4;
      uint32_t a_reg[Cfg::kHeads / 16][4];
#pragma unroll
      for (uint32_t kt = 0; kt < Cfg::kHeads / 16; ++kt) {
        ldsm_x4(&sm.sM[lane % 16][kt * 16 + (lane / 16) * 8], a_reg[kt]);
      }
#pragma unroll
      for (uint32_t nti = 0; nti < Cfg::kNtPerWarp; ++nti) {
        const uint32_t ncol = (warp * Cfg::kNtPerWarp + nti) * 8;
        float cacc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (uint32_t kt = 0; kt < Cfg::kHeads / 16; ++kt) {
          uint32_t b_reg[2];
          ldsm_x2_trans(&sm.sIn[kt * 16 + (lane % 16)][ncol], b_reg);
          hmma_m16n8k16_bf16(cacc, a_reg[kt], b_reg);
        }
        const uint32_t cc = (lane % 4) * 2;
        sm.sC[gr][ncol + cc] = static_cast<bf16_t>(cacc[0]);
        sm.sC[gr][ncol + cc + 1] = static_cast<bf16_t>(cacc[1]);
        sm.sC[gr + 8][ncol + cc] = static_cast<bf16_t>(cacc[2]);
        sm.sC[gr + 8][ncol + cc + 1] = static_cast<bf16_t>(cacc[3]);
      }
    }
    __syncthreads();

    if (tx < Cfg::kLocalHeads * 8) {
      const uint32_t sg = tx / 8;
      const uint32_t ql = tx % 8;
      const uint32_t g32 = ql / 2;
      const uint32_t col0 = ql * 16;
      float vals[16];
      float amax = 0.0f;
#pragma unroll
      for (uint32_t k = 0; k < 16; ++k) {
        vals[k] = static_cast<float>(sm.sC[sg][col0 + k]);
        amax = fmaxf(amax, fabsf(vals[k]));
      }
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
      const float scale = fmaxf(1e-10f, amax) * (1.0f / 448.0f);
      const float biased_exp = fminf(fmaxf(ceilf(__log2f(scale)) + 127.0f, 0.0f), 254.0f);
      const float inv_scale = exp2f(127.0f - biased_exp);

      int4 q_buf;
      auto* q_ptr = reinterpret_cast<fp8x2_e4m3_t*>(&q_buf);
#pragma unroll
      for (uint32_t k = 0; k < 16; k += 2) {
        q_ptr[k / 2] = fp8x2_e4m3_t{fp32x2_t{
            fminf(fmaxf(vals[k] * inv_scale, -448.0f), 448.0f),
            fminf(fmaxf(vals[k + 1] * inv_scale, -448.0f), 448.0f)}};
      }

      const uint32_t grp = sg / p.heads_per_group;
      const uint32_t h_in_g = sg % p.heads_per_group;
      const uint32_t group_dim = p.heads_per_group * Cfg::kHeadDim;
      const uint32_t num_k_groups = group_dim / 32u;
      const int64_t q_off = (static_cast<int64_t>(grp) * p.num_tokens + token) * group_dim +
                            static_cast<int64_t>(h_in_g) * Cfg::kHeadDim + cblk * Cfg::kColTile + col0;
      *reinterpret_cast<int4*>(p.output_q + q_off) = q_buf;

      if ((ql & 1u) == 0u) {
        const uint32_t sf_row = grp * p.num_tokens + token;
        const uint32_t sf_col = h_in_g * (Cfg::kHeadDim / 32u) + cblk * 4u + g32;
        p.output_sf[sf_swizzle_128x4_offset(sf_row, sf_col, num_k_groups)] = static_cast<uint8_t>(biased_exp);
      }
    }
    __syncthreads();
  }

  if (tx == 0) {
    const int64_t commit = 1 + (bx == 0 ? ((1ll << 32) - static_cast<int64_t>(nblocks)) : 0ll);
    atomicAdd(reinterpret_cast<unsigned long long*>(p.epoch), static_cast<unsigned long long>(commit));
    const int64_t sadd = 1 + (bx == 0 ? ((1ll << 20) - static_cast<int64_t>(nblocks)) : 0ll);
    atomicAdd(reinterpret_cast<unsigned long long*>(p.sync + 2), static_cast<unsigned long long>(sadd));
  }
}

template <
    uint32_t kWorldSize,
    bool kUsePDL,
    bool kHoist,
    uint32_t kHeads = 64,
    uint32_t kHeadDim = 512,
    uint32_t kRopeDim = 64>
struct CombinePushPostmixKernel {
  using Cfg = CombinePostmixConfig<kWorldSize, kHeads, kHeadDim, kRopeDim>;

  static void run(
      tvm::ffi::TensorView part,
      tvm::ffi::TensorView maxv,
      tvm::ffi::TensorView sumv,
      tvm::ffi::TensorView sink,
      tvm::ffi::TensorView peer_ptrs,
      tvm::ffi::TensorView epoch,
      tvm::ffi::TensorView sync,
      tvm::ffi::TensorView el,
      tvm::ffi::TensorView pos,
      tvm::ffi::TensorView rank_mix,
      tvm::ffi::TensorView freqs,
      tvm::ffi::TensorView output_q,
      tvm::ffi::TensorView output_sf,
      int64_t rank,
      int64_t slot_bytes,
      int64_t nt,
      int64_t kt,
      int64_t bt,
      int64_t tokens_per_req,
      int64_t c_ratio,
      int64_t heads_per_group,
      int64_t num_blocks) {
    using namespace host;
    const uint32_t num_tokens = static_cast<uint32_t>(part.size(0));
    if (num_tokens == 0) return;
    RuntimeCheck(peer_ptrs.numel() == static_cast<int64_t>(kWorldSize), "peer_ptrs size mismatch");
    RuntimeCheck(
        part.size(2) == Cfg::kLocalHeads && part.size(3) == Cfg::kHeadDim,
        "combine_push_postmix expects [T, NT, 16, 512]");
    RuntimeCheck(
        slot_bytes >= static_cast<int64_t>(num_tokens) * Cfg::kLocalHeads * Cfg::kHeadDim * 2,
        "combine_push_postmix slot_bytes too small");
    CombinePostmixParams<Cfg> p{};
    p.part = static_cast<const float*>(part.data_ptr());
    p.maxv = static_cast<const float*>(maxv.data_ptr());
    p.sumv = static_cast<const float*>(sumv.data_ptr());
    p.sink = static_cast<const float*>(sink.data_ptr());
    const auto* ptrs = static_cast<const int64_t*>(peer_ptrs.data_ptr());
    for (uint32_t i = 0; i < kWorldSize; ++i) p.push_slots[i] = reinterpret_cast<uint8_t*>(ptrs[i]);
    p.epoch = static_cast<int64_t*>(epoch.data_ptr());
    p.sync = static_cast<int32_t*>(sync.data_ptr());
    p.el = static_cast<const int32_t*>(el.data_ptr());
    p.pos = static_cast<const int64_t*>(pos.data_ptr());
    p.rank_mix = static_cast<const bf16_t*>(rank_mix.data_ptr());
    p.freqs = static_cast<const float*>(freqs.data_ptr());
    p.output_q = static_cast<fp8_e4m3_t*>(output_q.data_ptr());
    p.output_sf = static_cast<uint8_t*>(output_sf.data_ptr());
    p.slot_bytes = slot_bytes;
    p.num_tokens = num_tokens;
    p.nt = static_cast<uint32_t>(nt);
    p.kt = static_cast<uint32_t>(kt);
    p.bt = static_cast<uint32_t>(bt);
    p.rank = static_cast<uint32_t>(rank);
    p.tokens_per_req = static_cast<uint32_t>(tokens_per_req);
    p.c_ratio = static_cast<uint32_t>(c_ratio);
    p.heads_per_group = static_cast<uint32_t>(heads_per_group);

    const uint32_t grid = static_cast<uint32_t>(num_blocks);
    LaunchKernel(grid, Cfg::kThreads, part.device())
        .enable_pdl(kUsePDL)(combine_push_postmix_kernel<Cfg, kUsePDL, kHoist>, p);
  }
};

}  // namespace sglang::ernie55
