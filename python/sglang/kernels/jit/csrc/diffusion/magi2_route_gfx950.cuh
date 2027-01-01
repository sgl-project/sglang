// SPDX-License-Identifier: Apache-2.0
/// Native gfx950 (CDNA4) HIP BF16x3 fused router and zero-sort LDS histogram
/// for MAGI-2 multi-head MoE routing.

#pragma once

#ifndef USE_ROCM
#error "magi2_route_gfx950.cuh targets AMD CDNA4 (gfx950) with MFMA 16x16x32 BF16"
#endif

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <limits>
#include <math.h>

namespace sglang {

namespace diffusion::magi2_route_gfx950 {

using namespace ::sglang::host;

// Local bf16_t is the builtin __bf16 required by ext_vector_type, not sglang::bf16_t.
typedef __bf16 bf16_t;
typedef bf16_t bf16x8_t __attribute__((ext_vector_type(8)));
typedef float float4_t __attribute__((ext_vector_type(4)));

constexpr int kRouterThreads = 256;
constexpr int kHistThreads = 256;
constexpr int kTopK = 8;
constexpr int kMaxHistExperts = 512;
// T >= 98304 uses MT=2 (BT=128, occ=2); smaller T uses MT=1 (BT=64, occ=3).
constexpr int64_t kMt2Threshold = 98304;
constexpr int64_t kHistBlock512Threshold = 4096;

inline bool ranges_overlap(const void* a, size_t a_bytes, const void* b, size_t b_bytes) {
  if (a_bytes == 0 || b_bytes == 0) {
    return false;
  }
  const auto a_lo = reinterpret_cast<uintptr_t>(a);
  const auto b_lo = reinterpret_cast<uintptr_t>(b);
  const uintptr_t a_hi = a_lo + a_bytes;
  const uintptr_t b_hi = b_lo + b_bytes;
  return a_lo < b_hi && b_lo < a_hi;
}

__device__ __forceinline__ void cswap_asc_id(int& ia, float& sa, int& ib, float& sb) {
  if (ia > ib) {
    int ti = ia;
    ia = ib;
    ib = ti;
    float ts = sa;
    sa = sb;
    sb = ts;
  }
}

__device__ __forceinline__ void sort8_asc_id(int id[8], float w[8]) {
  cswap_asc_id(id[0], w[0], id[1], w[1]);
  cswap_asc_id(id[2], w[2], id[3], w[3]);
  cswap_asc_id(id[4], w[4], id[5], w[5]);
  cswap_asc_id(id[6], w[6], id[7], w[7]);
  cswap_asc_id(id[0], w[0], id[2], w[2]);
  cswap_asc_id(id[1], w[1], id[3], w[3]);
  cswap_asc_id(id[4], w[4], id[6], w[6]);
  cswap_asc_id(id[5], w[5], id[7], w[7]);
  cswap_asc_id(id[1], w[1], id[2], w[2]);
  cswap_asc_id(id[5], w[5], id[6], w[6]);
  cswap_asc_id(id[0], w[0], id[4], w[4]);
  cswap_asc_id(id[1], w[1], id[5], w[5]);
  cswap_asc_id(id[2], w[2], id[6], w[6]);
  cswap_asc_id(id[3], w[3], id[7], w[7]);
  cswap_asc_id(id[2], w[2], id[4], w[4]);
  cswap_asc_id(id[3], w[3], id[5], w[5]);
  cswap_asc_id(id[1], w[1], id[2], w[2]);
  cswap_asc_id(id[3], w[3], id[4], w[4]);
  cswap_asc_id(id[5], w[5], id[6], w[6]);
}

__device__ __forceinline__ int32_t score_to_ordered_i32(float v) {
  // Map NaN -> -INFINITY and -0.0f -> +0.0f, then bit-convert to signed int32
  // order so INT32_MIN is strictly smaller than -INFINITY (preserving distinct
  // lowest-ID selection even on all -inf/NaN rows with zero hot-loop overhead).
  float sc = (v == v) ? ((v == 0.0f) ? 0.0f : v) : -INFINITY;
  int32_t u = __float_as_int(sc);
  return (u < 0) ? (u ^ 0x7fffffff) : u;
}

// Swapped MFMA operand order (gate_expert, x_token) maps token = lane & 15 and
// expert = nt * 16 + (lane >> 4) * 4 + i directly from row-major tokens [T, H, D]
// and gate3 [3, H * E, D] via coalesced 128-bit loads without repacking gate3.
// Accumulates lo -> mid -> hi per 32-wide MFMA K-tile (24-bit FP32 gate precision).
// Uses wave-private LDS reduction instead of width-8 __shfl_xor, which exhibited
// nondeterministic lane 48..63 corruption at occupancy 2 on gfx950 ROCm LLVM-23.
template <int MT, int E, bool SORT_OUT, bool TOKEN_MAJOR>
__global__ __launch_bounds__(kRouterThreads, MT == 1 ? 3 : 2) void route_gfx950_kernel(
    const bf16_t* __restrict__ tok_ptr,
    const bf16_t* __restrict__ gate3_ptr,
    const float* __restrict__ bias_ptr,
    int32_t* __restrict__ ids_out,
    float* __restrict__ w_out,
    int64_t T,
    int H,
    int D,
    float route_scale,
    float norm_eps,
    bool route_norm) {
  static_assert(MT == 1 || MT == 2);
  static_assert(E == 32 || E == 64 || E == 128 || E == 256);

  constexpr int kNumWaves = 4;
  constexpr int kBlockTokens = kNumWaves * MT * 16;
  constexpr int kExpertTiles = E / 16;
  constexpr int kLoadRowsPerStep = kRouterThreads / 4;
  constexpr int kLoadIters = (E + kLoadRowsPerStep - 1) / kLoadRowsPerStep;
  constexpr int kLdsGateCols = 5;  // 16B padded stride for coalesced LDS access
  constexpr int kLdsEpiStride = E + 4;
  constexpr int kLdsRedStride = 9;
  constexpr int kPerLane = E / 8;

  union SharedMem {
    bf16x8_t g[2][E][kLdsGateCols];
    struct {
      float epi[kNumWaves][8][kLdsEpiStride];
      int32_t red_v[kNumWaves][8][kLdsRedStride];
      int32_t red_i[kNumWaves][8][kLdsRedStride];
    } s;
  };
  __shared__ SharedMem smem;

  const int64_t n_tiles = (T + kBlockTokens - 1) / kBlockTokens;
  const int64_t pid = static_cast<int64_t>(blockIdx.x);
  const int64_t h = pid / n_tiles;
  const int64_t tile = pid % n_tiles;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int frag = lane & 15;
  const int grp = lane >> 4;
  const int64_t t_wave = tile * kBlockTokens + wave * (MT * 16);

  const int64_t d64 = static_cast<int64_t>(D);
  const int64_t gstride = static_cast<int64_t>(H) * E * d64;
  const bf16_t* g_base = gate3_ptr + h * (static_cast<int64_t>(E) * d64);
  const int e_row0 = tid >> 2;
  const int g_col = tid & 3;

  float4_t acc0[kExpertTiles];
  float4_t acc1[MT >= 2 ? kExpertTiles : 1];
#pragma unroll
  for (int nt = 0; nt < kExpertTiles; ++nt) {
    acc0[nt] = float4_t{0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (MT >= 2) {
      acc1[nt] = float4_t{0.0f, 0.0f, 0.0f, 0.0f};
    }
  }

  const int64_t tm0 = t_wave + frag;
  const int64_t tm1 = t_wave + 16 + frag;
  const bool v0 = tm0 < T;
  const bool v1 = (MT >= 2) && (tm1 < T);
  const bf16_t* xp0 = tok_ptr + ((v0 ? tm0 : int64_t{0}) * H + h) * d64 + grp * 8;
  const bf16_t* xp1 = tok_ptr + ((v1 ? tm1 : int64_t{0}) * H + h) * d64 + grp * 8;

  // Stage k = 0, lo residual (term 2) into buffer 0.
  {
    const bf16_t* gp = g_base + 2 * gstride + g_col * 8;
#pragma unroll
    for (int s = 0; s < kLoadIters; ++s) {
      const int er = e_row0 + s * kLoadRowsPerStep;
      if constexpr (E >= kLoadRowsPerStep) {
        smem.g[0][er][g_col] = *reinterpret_cast<const bf16x8_t*>(gp + static_cast<int64_t>(er) * d64);
      } else if (er < E) {
        smem.g[0][er][g_col] = *reinterpret_cast<const bf16x8_t*>(gp + static_cast<int64_t>(er) * d64);
      }
    }
  }
  bf16x8_t x0 = v0 ? *reinterpret_cast<const bf16x8_t*>(xp0) : bf16x8_t{};
  bf16x8_t x1 = v1 ? *reinterpret_cast<const bf16x8_t*>(xp1) : bf16x8_t{};
  __syncthreads();

  auto compute_buf = [&](int b) {
    bf16x8_t g_cur = smem.g[b][frag][grp];
#pragma unroll
    for (int nt = 0; nt < kExpertTiles; ++nt) {
      bf16x8_t g_nxt{};
      if (nt + 1 < kExpertTiles) {
        g_nxt = smem.g[b][(nt + 1) * 16 + frag][grp];
      }
      acc0[nt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(g_cur, x0, acc0[nt], 0, 0, 0);
      if constexpr (MT >= 2) {
        acc1[nt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(g_cur, x1, acc1[nt], 0, 0, 0);
      }
      if (nt + 1 < kExpertTiles) {
        g_cur = g_nxt;
      }
    }
  };

  auto load_gate_regs = [&](const bf16_t* gp, bf16x8_t out_reg[kLoadIters]) {
#pragma unroll
    for (int s = 0; s < kLoadIters; ++s) {
      const int er = e_row0 + s * kLoadRowsPerStep;
      if constexpr (E >= kLoadRowsPerStep) {
        out_reg[s] = *reinterpret_cast<const bf16x8_t*>(gp + static_cast<int64_t>(er) * d64);
      } else if (er < E) {
        out_reg[s] = *reinterpret_cast<const bf16x8_t*>(gp + static_cast<int64_t>(er) * d64);
      }
    }
  };

  auto store_gate_smem = [&](int nbuf, const bf16x8_t in_reg[kLoadIters]) {
#pragma unroll
    for (int s = 0; s < kLoadIters; ++s) {
      const int er = e_row0 + s * kLoadRowsPerStep;
      if constexpr (E >= kLoadRowsPerStep) {
        smem.g[nbuf][er][g_col] = in_reg[s];
      } else if (er < E) {
        smem.g[nbuf][er][g_col] = in_reg[s];
      }
    }
  };

  int buf = 0;
  for (int k = 0; k < D; k += 32) {
    // Accumulate lo (in buf), prefetch mid (term 1).
    {
      bf16x8_t gp_reg[kLoadIters];
      load_gate_regs(g_base + gstride + k + g_col * 8, gp_reg);
      compute_buf(buf);
      const int nbuf = buf ^ 1;
      store_gate_smem(nbuf, gp_reg);
      __syncthreads();
      buf = nbuf;
    }
    // Accumulate mid (in buf), prefetch hi (term 0).
    {
      bf16x8_t gp_reg[kLoadIters];
      load_gate_regs(g_base + k + g_col * 8, gp_reg);
      compute_buf(buf);
      const int nbuf = buf ^ 1;
      store_gate_smem(nbuf, gp_reg);
      __syncthreads();
      buf = nbuf;
    }
    // Accumulate hi (in buf), prefetch next k's lo (term 2) and tokens.
    {
      bf16x8_t gp_reg[kLoadIters];
      bf16x8_t nx0{};
      bf16x8_t nx1{};
      const int nk = k + 32;
      if (nk < D) {
        load_gate_regs(g_base + 2 * gstride + nk + g_col * 8, gp_reg);
        nx0 = v0 ? *reinterpret_cast<const bf16x8_t*>(xp0 + nk) : bf16x8_t{};
        if constexpr (MT >= 2) {
          nx1 = v1 ? *reinterpret_cast<const bf16x8_t*>(xp1 + nk) : bf16x8_t{};
        }
      }
      compute_buf(buf);
      if (nk < D) {
        const int nbuf = buf ^ 1;
        store_gate_smem(nbuf, gp_reg);
        x0 = nx0;
        if constexpr (MT >= 2) {
          x1 = nx1;
        }
        __syncthreads();
        buf = nbuf;
      }
    }
  }
  __syncthreads();

  const float* bias_h = bias_ptr + h * E;
  const int sub_id = lane >> 3;
  const int sub_lane = lane & 7;
  const int e0 = sub_lane * kPerLane;
  constexpr int32_t kConsumedScore = std::numeric_limits<int32_t>::min();

  auto run_tile = [&](const float4_t a[kExpertTiles], int64_t tb) {
    for (int c = 0; c < 2; ++c) {
      if ((frag >> 3) == c) {
        const int lr = frag & 7;
#pragma unroll
        for (int nt = 0; nt < kExpertTiles; ++nt) {
          *reinterpret_cast<float4_t*>(&smem.s.epi[wave][lr][nt * 16 + grp * 4]) = a[nt];
        }
      }
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

      const int64_t tok = tb + c * 8 + sub_id;
      const float* row_ptr = smem.s.epi[wave][sub_id];

      int32_t bv[kPerLane];
      if (tok < T) {
#pragma unroll
        for (int i = 0; i < kPerLane; i += 4) {
          const float4 x4 = *reinterpret_cast<const float4*>(row_ptr + e0 + i);
          const float4 b4 = *reinterpret_cast<const float4*>(bias_h + e0 + i);
          bv[i + 0] = score_to_ordered_i32(__fdiv_rn(1.0f, 1.0f + expf(-x4.x)) + b4.x);
          bv[i + 1] = score_to_ordered_i32(__fdiv_rn(1.0f, 1.0f + expf(-x4.y)) + b4.y);
          bv[i + 2] = score_to_ordered_i32(__fdiv_rn(1.0f, 1.0f + expf(-x4.z)) + b4.z);
          bv[i + 3] = score_to_ordered_i32(__fdiv_rn(1.0f, 1.0f + expf(-x4.w)) + b4.w);
        }
      } else {
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
          bv[i] = kConsumedScore;
        }
      }

      int sel_id[kTopK];
#pragma unroll
      for (int k = 0; k < kTopK; ++k) {
        int32_t lv = bv[0];
        int li = 0;
#pragma unroll
        for (int i = 1; i < kPerLane; ++i) {
          if (bv[i] > lv) {
            lv = bv[i];
            li = i;
          }
        }
        smem.s.red_v[wave][sub_id][sub_lane] = lv;
        smem.s.red_i[wave][sub_id][sub_lane] = e0 + li;
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

        int32_t gm = smem.s.red_v[wave][sub_id][0];
        int wl = 0;
#pragma unroll
        for (int r = 1; r < 8; ++r) {
          const int32_t vr = smem.s.red_v[wave][sub_id][r];
          if (vr > gm) {
            gm = vr;
            wl = r;
          }
        }
        sel_id[k] = smem.s.red_i[wave][sub_id][wl];
        if (sub_lane == wl) {
#pragma unroll
          for (int i = 0; i < kPerLane; ++i) {
            if (i == li) {
              bv[i] = kConsumedScore;
            }
          }
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
      }

      if (sub_lane == 0 && tok < T) {
        float sel_sc[kTopK];
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
          const float x = row_ptr[sel_id[k]];
          sel_sc[k] = __fdiv_rn(1.0f, 1.0f + expf(-x));
        }
        if (route_norm) {
          // Match PyTorch ROCm F.normalize(p=1) pairwise reduction on 8 elements.
          const float s01 = fabsf(sel_sc[0]) + fabsf(sel_sc[1]);
          const float s23 = fabsf(sel_sc[2]) + fabsf(sel_sc[3]);
          const float s45 = fabsf(sel_sc[4]) + fabsf(sel_sc[5]);
          const float s67 = fabsf(sel_sc[6]) + fabsf(sel_sc[7]);
          const float denom = fmaxf((s01 + s23) + (s45 + s67), norm_eps);
#pragma unroll
          for (int k = 0; k < kTopK; ++k) {
            sel_sc[k] = __fdiv_rn(sel_sc[k], denom) * route_scale;
          }
        } else {
#pragma unroll
          for (int k = 0; k < kTopK; ++k) {
            sel_sc[k] = sel_sc[k] * route_scale;
          }
        }
        if constexpr (SORT_OUT) {
          sort8_asc_id(sel_id, sel_sc);
        }
        const int64_t row_idx = TOKEN_MAJOR ? (tok * H + h) : (h * T + tok);
        const int32_t id_bias = TOKEN_MAJOR ? static_cast<int32_t>(h * E) : 0;
        *reinterpret_cast<int4*>(ids_out + row_idx * kTopK) =
            int4{sel_id[0] + id_bias, sel_id[1] + id_bias, sel_id[2] + id_bias, sel_id[3] + id_bias};
        *reinterpret_cast<int4*>(ids_out + row_idx * kTopK + 4) =
            int4{sel_id[4] + id_bias, sel_id[5] + id_bias, sel_id[6] + id_bias, sel_id[7] + id_bias};
        *reinterpret_cast<float4*>(w_out + row_idx * kTopK) = float4{sel_sc[0], sel_sc[1], sel_sc[2], sel_sc[3]};
        *reinterpret_cast<float4*>(w_out + row_idx * kTopK + 4) = float4{sel_sc[4], sel_sc[5], sel_sc[6], sel_sc[7]};
      }
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    }
  };

  run_tile(acc0, t_wave);
  if constexpr (MT >= 2) {
    run_tile(acc1, t_wave + 16);
  }
}

// Zero-sort LDS histogram: LDS atomicAdd returns each slot's intra-CTA rank
// while accumulating per-expert counts, taking at most 1 global atomic per
// active expert per CTA with zero sort/cumsum/gather passes.
template <int BLOCK_TOKS, bool TOKEN_MAJOR>
__global__ __launch_bounds__(kHistThreads, 4) void expert_ranks_lds_kernel(
    const int32_t* __restrict__ ids_ptr,
    int32_t* __restrict__ ranks_ptr,
    int32_t* __restrict__ counts_ptr,
    int64_t T,
    int H,
    int E) {
  static_assert(BLOCK_TOKS == 256 || BLOCK_TOKS == 512);
  constexpr int kToksPerThread = BLOCK_TOKS / kHistThreads;

  __shared__ int32_t s_cnt[kMaxHistExperts];
  __shared__ int32_t s_base[kMaxHistExperts];

  const int tid = static_cast<int>(threadIdx.x);
  for (int e = tid; e < E; e += kHistThreads) {
    s_cnt[e] = 0;
  }
  __syncthreads();

  const int64_t n_tiles = (T + BLOCK_TOKS - 1) / BLOCK_TOKS;
  const int64_t pid = static_cast<int64_t>(blockIdx.x);
  const int64_t h = pid / n_tiles;
  const int64_t t0 = (pid % n_tiles) * BLOCK_TOKS;
  const int32_t id_sub = TOKEN_MAJOR ? static_cast<int32_t>(h * E) : 0;
  const uint32_t num_exp_u32 = static_cast<uint32_t>(E);

  int32_t le[kToksPerThread][kTopK];
  int32_t lr[kToksPerThread][kTopK];
  bool tv[kToksPerThread];

#pragma unroll
  for (int i = 0; i < kToksPerThread; ++i) {
    const int64_t tok = t0 + i * kHistThreads + tid;
    tv[i] = tok < T;
    if (tv[i]) {
      const int64_t row = TOKEN_MAJOR ? (tok * H + h) : (h * T + tok);
      const int4 v0 = *reinterpret_cast<const int4*>(ids_ptr + row * kTopK);
      const int4 v1 = *reinterpret_cast<const int4*>(ids_ptr + row * kTopK + 4);
      le[i][0] = v0.x - id_sub;
      le[i][1] = v0.y - id_sub;
      le[i][2] = v0.z - id_sub;
      le[i][3] = v0.w - id_sub;
      le[i][4] = v1.x - id_sub;
      le[i][5] = v1.y - id_sub;
      le[i][6] = v1.z - id_sub;
      le[i][7] = v1.w - id_sub;
#pragma unroll
      for (int k = 0; k < kTopK; ++k) {
        const uint32_t exp_u32 = static_cast<uint32_t>(le[i][k]);
        lr[i][k] = (exp_u32 < num_exp_u32) ? atomicAdd(&s_cnt[exp_u32], 1) : 0;
      }
    }
  }
  __syncthreads();

  const int64_t count_base = h * static_cast<int64_t>(E);
  for (int e = tid; e < E; e += kHistThreads) {
    const int32_t c = s_cnt[e];
    s_base[e] = (c > 0) ? atomicAdd(&counts_ptr[count_base + e], c) : 0;
  }
  __syncthreads();

  auto resolve_rank = [&](int32_t e, int32_t r) -> int32_t {
    const uint32_t exp_u32 = static_cast<uint32_t>(e);
    return (exp_u32 < num_exp_u32) ? (s_base[exp_u32] + r) : 0;
  };

#pragma unroll
  for (int i = 0; i < kToksPerThread; ++i) {
    if (tv[i]) {
      const int64_t tok = t0 + i * kHistThreads + tid;
      const int64_t row = TOKEN_MAJOR ? (tok * H + h) : (h * T + tok);
      const int4 r0 = {
          resolve_rank(le[i][0], lr[i][0]),
          resolve_rank(le[i][1], lr[i][1]),
          resolve_rank(le[i][2], lr[i][2]),
          resolve_rank(le[i][3], lr[i][3])};
      const int4 r1 = {
          resolve_rank(le[i][4], lr[i][4]),
          resolve_rank(le[i][5], lr[i][5]),
          resolve_rank(le[i][6], lr[i][6]),
          resolve_rank(le[i][7], lr[i][7])};
      *reinterpret_cast<int4*>(ranks_ptr + row * kTopK) = r0;
      *reinterpret_cast<int4*>(ranks_ptr + row * kTopK + 4) = r1;
    }
  }
}

struct RouteArgs {
  const bf16_t* tok_ptr;
  const bf16_t* gate3_ptr;
  const float* bias_ptr;
  int32_t* ids_out;
  float* w_out;
  int64_t T;
  int H;
  int E;
  int D;
  float route_scale;
  float norm_eps;
  bool route_norm;
  bool token_major;
  hipStream_t stream;
};

template <int MT, int E, bool SORT_OUT, bool TOKEN_MAJOR>
void launch_route(const RouteArgs& a) {
  constexpr int kBlockTokens = 4 * MT * 16;
  constexpr int64_t kMaxBlocks = static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) / kRouterThreads;
  const int64_t blocks = static_cast<int64_t>(a.H) * ((a.T + kBlockTokens - 1) / kBlockTokens);
  RuntimeCheck(blocks <= kMaxBlocks, "router grid exceeds HIP 32-bit work-item limit: ", blocks);
  route_gfx950_kernel<MT, E, SORT_OUT, TOKEN_MAJOR>
      <<<dim3(static_cast<uint32_t>(blocks)), dim3(kRouterThreads), 0, a.stream>>>(
          a.tok_ptr,
          a.gate3_ptr,
          a.bias_ptr,
          a.ids_out,
          a.w_out,
          a.T,
          a.H,
          a.D,
          a.route_scale,
          a.norm_eps,
          a.route_norm);
}

template <bool SORT_OUT, bool TOKEN_MAJOR>
void dispatch_route_layout(const RouteArgs& a) {
  switch (a.E) {
    case 32:
      launch_route<1, 32, SORT_OUT, TOKEN_MAJOR>(a);
      break;
    case 64:
      launch_route<1, 64, SORT_OUT, TOKEN_MAJOR>(a);
      break;
    case 128:
      launch_route<1, 128, SORT_OUT, TOKEN_MAJOR>(a);
      break;
    case 256:
      if (a.T >= kMt2Threshold) {
        launch_route<2, 256, SORT_OUT, TOKEN_MAJOR>(a);
      } else {
        launch_route<1, 256, SORT_OUT, TOKEN_MAJOR>(a);
      }
      break;
    default:
      RuntimeCheck(false, "magi2_route_gfx950 supports E in {32, 64, 128, 256}, got ", a.E);
  }
}

template <int BLOCK_TOKS, bool TOKEN_MAJOR>
void launch_hist(
    const int32_t* ids_ptr, int32_t* ranks_ptr, int32_t* counts_ptr, int64_t T, int H, int E, hipStream_t stream) {
  constexpr int64_t kMaxBlocks = static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) / kHistThreads;
  const int64_t blocks = static_cast<int64_t>(H) * ((T + BLOCK_TOKS - 1) / BLOCK_TOKS);
  RuntimeCheck(blocks <= kMaxBlocks, "histogram grid exceeds HIP 32-bit work-item limit: ", blocks);
  expert_ranks_lds_kernel<BLOCK_TOKS, TOKEN_MAJOR>
      <<<dim3(static_cast<uint32_t>(blocks)), dim3(kHistThreads), 0, stream>>>(ids_ptr, ranks_ptr, counts_ptr, T, H, E);
}

}  // namespace diffusion::magi2_route_gfx950

struct Magi2RouteGfx950Kernel {
  static void
  run(const tvm::ffi::TensorView tokens,
      const tvm::ffi::TensorView gate3,
      const tvm::ffi::TensorView expert_bias,
      const tvm::ffi::TensorView ids_out,
      const tvm::ffi::TensorView w_out,
      double route_scale,
      double norm_eps,
      bool route_norm,
      bool token_major) {
    using namespace host;
    namespace impl = diffusion::magi2_route_gfx950;

    auto T_ = SymbolicSize{"num_tokens"};
    auto H_ = SymbolicSize{"heads"};
    auto D_ = SymbolicSize{"head_dim"};
    auto HE_ = SymbolicSize{"heads_times_experts"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({T_, H_, D_}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(tokens);
    TensorMatcher({3, HE_, D_}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(gate3);
    TensorMatcher({HE_}).with_dtype<fp32_t>().with_device(device_).ensure_alignment(16).verify(expert_bias);

    const int64_t T = T_.unwrap();
    const int64_t H64 = H_.unwrap();
    const int64_t D64 = D_.unwrap();
    const int64_t HE = HE_.unwrap();

    RuntimeCheck(H64 >= 1 && H64 <= std::numeric_limits<int>::max(), "invalid heads: ", H64);
    RuntimeCheck(D64 > 0 && D64 % 32 == 0 && D64 <= std::numeric_limits<int>::max(), "invalid head_dim: ", D64);
    RuntimeCheck(HE > 0 && HE % H64 == 0 && HE <= std::numeric_limits<int32_t>::max(), "invalid heads*experts: ", HE);
    const int64_t E64 = HE / H64;
    RuntimeCheck(
        E64 == 32 || E64 == 64 || E64 == 128 || E64 == 256,
        "magi2_route_gfx950 supports E in {32, 64, 128, 256}, got ",
        E64);

    if (token_major) {
      TensorMatcher({T * H64, impl::kTopK})
          .with_dtype<int32_t>()
          .with_device(device_)
          .ensure_alignment(16)
          .verify(ids_out);
      TensorMatcher({T * H64, impl::kTopK})
          .with_dtype<fp32_t>()
          .with_device(device_)
          .ensure_alignment(16)
          .verify(w_out);
    } else {
      TensorMatcher({H64, T, impl::kTopK})
          .with_dtype<int32_t>()
          .with_device(device_)
          .ensure_alignment(16)
          .verify(ids_out);
      TensorMatcher({H64, T, impl::kTopK}).with_dtype<fp32_t>().with_device(device_).ensure_alignment(16).verify(w_out);
    }

    if (T == 0) {
      return;
    }

    const size_t tok_bytes = static_cast<size_t>(T * H64 * D64) * sizeof(bf16_t);
    const size_t gate_bytes = static_cast<size_t>(3 * HE * D64) * sizeof(bf16_t);
    const size_t bias_bytes = static_cast<size_t>(HE) * sizeof(float);
    const size_t out_bytes = static_cast<size_t>(T * H64 * impl::kTopK) * sizeof(float);
    CHECK_HOST(!impl::ranges_overlap(ids_out.data_ptr(), out_bytes, w_out.data_ptr(), out_bytes))
        << "ids_out and w_out must not overlap";
    CHECK_HOST(!impl::ranges_overlap(ids_out.data_ptr(), out_bytes, tokens.data_ptr(), tok_bytes))
        << "ids_out must not overlap tokens";
    CHECK_HOST(!impl::ranges_overlap(ids_out.data_ptr(), out_bytes, gate3.data_ptr(), gate_bytes))
        << "ids_out must not overlap gate3";
    CHECK_HOST(!impl::ranges_overlap(ids_out.data_ptr(), out_bytes, expert_bias.data_ptr(), bias_bytes))
        << "ids_out must not overlap expert_bias";
    CHECK_HOST(!impl::ranges_overlap(w_out.data_ptr(), out_bytes, tokens.data_ptr(), tok_bytes))
        << "w_out must not overlap tokens";
    CHECK_HOST(!impl::ranges_overlap(w_out.data_ptr(), out_bytes, gate3.data_ptr(), gate_bytes))
        << "w_out must not overlap gate3";
    CHECK_HOST(!impl::ranges_overlap(w_out.data_ptr(), out_bytes, expert_bias.data_ptr(), bias_bytes))
        << "w_out must not overlap expert_bias";

    impl::RouteArgs a;
    a.tok_ptr = reinterpret_cast<const impl::bf16_t*>(tokens.data_ptr());
    a.gate3_ptr = reinterpret_cast<const impl::bf16_t*>(gate3.data_ptr());
    a.bias_ptr = static_cast<const float*>(expert_bias.data_ptr());
    a.ids_out = static_cast<int32_t*>(ids_out.data_ptr());
    a.w_out = static_cast<float*>(w_out.data_ptr());
    a.T = T;
    a.H = static_cast<int>(H64);
    a.E = static_cast<int>(E64);
    a.D = static_cast<int>(D64);
    a.route_scale = static_cast<float>(route_scale);
    a.norm_eps = static_cast<float>(norm_eps);
    a.route_norm = route_norm;
    a.token_major = token_major;
    a.stream = LaunchKernel::resolve_device(device_.unwrap());

    if (token_major) {
      impl::dispatch_route_layout<false, true>(a);
    } else {
      impl::dispatch_route_layout<true, false>(a);
    }
    RuntimeDeviceCheck();
  }
};

struct Magi2ExpertRanksGfx950Kernel {
  static void
  run(const tvm::ffi::TensorView ids,
      const tvm::ffi::TensorView ranks,
      const tvm::ffi::TensorView counts,
      int64_t heads,
      int64_t experts,
      bool token_major) {
    using namespace host;
    namespace impl = diffusion::magi2_route_gfx950;

    RuntimeCheck(heads >= 1 && heads <= std::numeric_limits<int>::max(), "invalid heads: ", heads);
    RuntimeCheck(
        experts >= 1 && experts <= impl::kMaxHistExperts,
        "magi2_expert_ranks_gfx950 supports 1 <= E <= ",
        impl::kMaxHistExperts,
        ", got ",
        experts);
    RuntimeCheck(heads * experts <= std::numeric_limits<int32_t>::max(), "heads * experts overflows int32");

    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    int64_t T = 0;
    if (token_major) {
      auto TH_ = SymbolicSize{"tokens_times_heads"};
      TensorMatcher({TH_, impl::kTopK}).with_dtype<int32_t>().with_device(device_).ensure_alignment(16).verify(ids);
      TensorMatcher({TH_, impl::kTopK}).with_dtype<int32_t>().with_device(device_).ensure_alignment(16).verify(ranks);
      TensorMatcher({heads * experts}).with_dtype<int32_t>().with_device(device_).verify(counts);
      const int64_t TH = TH_.unwrap();
      RuntimeCheck(TH % heads == 0, "ids rows (", TH, ") must be divisible by heads (", heads, ")");
      T = TH / heads;
    } else {
      auto T_ = SymbolicSize{"num_tokens"};
      TensorMatcher({heads, T_, impl::kTopK})
          .with_dtype<int32_t>()
          .with_device(device_)
          .ensure_alignment(16)
          .verify(ids);
      TensorMatcher({heads, T_, impl::kTopK})
          .with_dtype<int32_t>()
          .with_device(device_)
          .ensure_alignment(16)
          .verify(ranks);
      TensorMatcher({heads, experts}).with_dtype<int32_t>().with_device(device_).verify(counts);
      T = T_.unwrap();
    }

    if (T == 0) {
      return;
    }

    RuntimeCheck(T <= std::numeric_limits<int32_t>::max() / impl::kTopK, "T * top_k may overflow int32 counts: ", T);

    const size_t slot_bytes = static_cast<size_t>(T * heads * impl::kTopK) * sizeof(int32_t);
    const size_t cnt_bytes = static_cast<size_t>(heads * experts) * sizeof(int32_t);
    CHECK_HOST(!impl::ranges_overlap(ranks.data_ptr(), slot_bytes, ids.data_ptr(), slot_bytes))
        << "ranks must not overlap ids";
    CHECK_HOST(!impl::ranges_overlap(counts.data_ptr(), cnt_bytes, ids.data_ptr(), slot_bytes))
        << "counts must not overlap ids";
    CHECK_HOST(!impl::ranges_overlap(counts.data_ptr(), cnt_bytes, ranks.data_ptr(), slot_bytes))
        << "counts must not overlap ranks";

    const auto* ids_ptr = static_cast<const int32_t*>(ids.data_ptr());
    auto* ranks_ptr = static_cast<int32_t*>(ranks.data_ptr());
    auto* counts_ptr = static_cast<int32_t*>(counts.data_ptr());
    const int H = static_cast<int>(heads);
    const int E = static_cast<int>(experts);
    hipStream_t stream = LaunchKernel::resolve_device(device_.unwrap());

    if (token_major) {
      if (T >= impl::kHistBlock512Threshold) {
        impl::launch_hist<512, true>(ids_ptr, ranks_ptr, counts_ptr, T, H, E, stream);
      } else {
        impl::launch_hist<256, true>(ids_ptr, ranks_ptr, counts_ptr, T, H, E, stream);
      }
    } else {
      if (T >= impl::kHistBlock512Threshold) {
        impl::launch_hist<512, false>(ids_ptr, ranks_ptr, counts_ptr, T, H, E, stream);
      } else {
        impl::launch_hist<256, false>(ids_ptr, ranks_ptr, counts_ptr, T, H, E, stream);
      }
    }
    RuntimeDeviceCheck();
  }
};

}  // namespace sglang
