// SPDX-License-Identifier: Apache-2.0
// SM120 indexed BF16 routed experts for small token batches (M = 1..16).
//
// Two launches replace alignment, gate/up GEMM, SiLU-and-multiply, down GEMM
// and route reduction. Selected expert IDs index the weight banks directly:
//   gate_up_act:  act[t * 8 + j] = bf16(silu(bf16(Wg[e] x[t])) * bf16(Wu[e] x[t]))
//   down_combine: out[t] = bf16(sum_j f32(bf16(w[t, j] * (Wd[e] act[t * 8 + j]))))
// Every BF16 rounding barrier of the Triton MoE sequence is preserved. Dot
// products accumulate in FP32 via m16n8k16 tensor-core steps in ascending K
// order, with expert weights as the row operand and tokens as columns.
//
// Two specialized paths cover M = 1..4 (warp-deduplicated shared-memory route
// table, direct single-token fast path) and M = 5..16 (register-held routes
// with an 8-word selected-expert bitmap and 8-token m16n8k16 column panels).

#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/activation.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cuda_bf16.h>

namespace sglang::routed_bf16_sm120 {

namespace {

constexpr int kTopK = 8;
constexpr int kMaxExperts = 256;
constexpr int kLowMMaxTokens = 4;
constexpr int kLowMMaxRoutes = kLowMMaxTokens * kTopK;
// Up to this many low-M gate/up passes run one per warp; beyond it every warp
// runs two. Tuned on 188-SM RTX PRO 6000 Blackwell.
constexpr int kOnePassUnits = 448;

constexpr int kPanelTokens = 8;  // token columns of one m16n8k16 panel
constexpr int kMaxPanels = 2;
constexpr int kVerifyMaxTokens = kMaxPanels * kPanelTokens;
constexpr int kWords = kMaxExperts / 32;  // 32-bit words of the expert bitmap
constexpr uint32_t kFull = 0xFFFFFFFFu;

// Copy BF16 object representations without dereferencing a uint4 alias. The
// host checks 16B alignment, and each K offset is a multiple of 8 BF16s.
__device__ __forceinline__ uint4 load_vector(void const* ptr) {
  uint4 v;
  memcpy(&v, __builtin_assume_aligned(ptr, alignof(uint4)), sizeof(v));
  return v;
}

// An ID outside [0, num_experts) is a dropped route (-1 marks padding): it reads
// no weights and adds zero to its token.
__device__ __forceinline__ bool is_routed(int expert, int num_experts) {
  return static_cast<unsigned>(expert) < static_cast<unsigned>(num_experts);
}

__device__ __forceinline__ int load_expert(int const* ptr, int num_experts) {
  int const expert = *ptr;
  return is_routed(expert, num_experts) ? expert : -1;
}

// kPolicy selects the weight load: 0 default, 1 cache-streaming, 2 no L1 allocation.
template <int kPolicy>
__device__ __forceinline__ uint4 load_weight(void const* ptr) {
  uint4 v;
  if constexpr (kPolicy == 1) {
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
  } else if constexpr (kPolicy == 2) {
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
  } else {
    v = load_vector(ptr);
  }
  return v;
}

// Four lanes of a group each hold 16 bytes of one row. Afterwards lane t
// holds word t of lanes 0..3: the row's two m16n8k16 fragments (low and high
// K halves) for each of two consecutive K=16 steps.
__device__ __forceinline__ void
transpose_4x4(uint4 v, int tid_g, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  int const odd = tid_g & 1;
  uint32_t const p0 = __shfl_xor_sync(kFull, odd ? v.x : v.y, 1);
  uint32_t const p1 = __shfl_xor_sync(kFull, odd ? v.z : v.w, 1);
  uint32_t const u0 = odd ? p0 : v.x;
  uint32_t const u1 = odd ? v.y : p0;
  uint32_t const u2 = odd ? p1 : v.z;
  uint32_t const u3 = odd ? v.w : p1;
  int const hi = (tid_g >> 1) & 1;
  uint32_t const q0 = __shfl_xor_sync(kFull, hi ? u0 : u2, 2);
  uint32_t const q1 = __shfl_xor_sync(kFull, hi ? u1 : u3, 2);
  r0 = hi ? q0 : u0;
  r1 = hi ? q1 : u1;
  r2 = hi ? u2 : q0;
  r3 = hi ? u3 : q1;
}

__device__ __forceinline__ void
mma_bf16_m16n8k16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// --- M = 1..4 route grouping ---

struct LowMRoutes {
  int unit_expert[kLowMMaxRoutes];
  int unit_route[kLowMMaxRoutes][kLowMMaxTokens];
  int units;
};

// Group the selected routes by expert. Executed by one full warp. The IDs of
// one token must be distinct, as top-k selection guarantees.
__device__ __forceinline__ void
group_lowm_routes(int const* __restrict__ ids, int tokens, int num_experts, LowMRoutes& s, int lane) {
  int const routes = tokens * kTopK;
  int const id = lane < routes ? load_expert(ids + lane, num_experts) : -1;
#pragma unroll
  for (int t = 0; t < kLowMMaxTokens; ++t)
    s.unit_route[lane][t] = -1;
  int canon = lane;
#pragma unroll
  for (int shift = 1; shift < kLowMMaxRoutes; ++shift) {
    int const other = __shfl_up_sync(kFull, id, shift);
    if (lane >= shift && other == id) canon = lane - shift;
  }
  bool const valid = id >= 0;
  uint32_t const first = __ballot_sync(kFull, valid && canon == lane);
  int const unit = __popc(first & ((1u << canon) - 1u));
  __syncwarp();
  if (valid) {
    s.unit_route[unit][lane >> 3] = lane;
    if (canon == lane) s.unit_expert[unit] = id;
  }
  if (lane == 0) s.units = __popc(first);
}

// --- M = 5..16 register bitmap route grouping ---

template <int kPanels>
struct VerifyRoutes {
  int id[2 * kPanels];
  uint32_t selected[kWords];
  int units;
};

template <int kPanels>
__device__ __forceinline__ void
load_verify_routes(int const* __restrict__ ids, int tokens, int num_experts, int lane, VerifyRoutes<kPanels>& r) {
  int const routes = tokens * kTopK;
#pragma unroll
  for (int c = 0; c < 2 * kPanels; ++c) {
    int const route = c * 32 + lane;
    r.id[c] = route < routes ? load_expert(ids + route, num_experts) : -1;
  }
  r.units = 0;
#pragma unroll
  for (int w = 0; w < kWords; ++w) {
    uint32_t word = 0u;
#pragma unroll
    for (int c = 0; c < 2 * kPanels; ++c) {
      word |= (r.id[c] >> 5) == w ? 1u << (r.id[c] & 31) : 0u;
    }
#pragma unroll
    for (int shift = 16; shift > 0; shift >>= 1)
      word |= __shfl_xor_sync(kFull, word, shift);
    r.selected[w] = word;
    r.units += __popc(word);
  }
}

template <int kPanels>
__device__ __forceinline__ int verify_unit_expert(VerifyRoutes<kPanels> const& r, int u, int lane) {
  int mine = -1;
  int below = 0;
#pragma unroll
  for (int w = 0; w < kWords; ++w) {
    uint32_t const word = r.selected[w];
    if (((word >> lane) & 1u) && below + __popc(word & ((1u << lane) - 1u)) == u) mine = w * 32 + lane;
    below += __popc(word);
  }
  uint32_t const owner = __ballot_sync(kFull, mine >= 0);
  return device::warp::broadcast(mine, __ffs(owner) - 1);
}

template <int kPanels>
__device__ __forceinline__ void match_verify_routes(VerifyRoutes<kPanels> const& r, int expert, uint64_t* hit) {
#pragma unroll
  for (int p = 0; p < kPanels; ++p) {
    uint32_t const low = __ballot_sync(kFull, r.id[2 * p] == expert);
    uint32_t const high = __ballot_sync(kFull, r.id[2 * p + 1] == expert);
    hit[p] = static_cast<uint64_t>(high) << 32 | low;
  }
}

__device__ __forceinline__ int panel_route(uint64_t hit, int panel, int column) {
  uint32_t const routes = static_cast<uint32_t>(hit >> (column * 8)) & 0xFFu;
  return routes ? (panel * kPanelTokens + column) * kTopK + __ffs(routes) - 1 : -1;
}

}  // namespace

// --- Low-M (1..4 tokens) kernels ---

template <int kH, int kI, int kUnroll, int kPolicy, bool kDirect>
__global__ void gate_up_act_lowm_kernel(
    __nv_bfloat16 const* __restrict__ x,
    int const* __restrict__ ids,
    __nv_bfloat16 const* __restrict__ w13,
    __nv_bfloat16* __restrict__ act,
    int tokens,
    int num_experts,
    int flags) {
  constexpr int kSteps = kH / 32;
  constexpr int kBlocks = kI / 16;
  static_assert(kH % 32 == 0 && kI % 16 == 0 && kSteps % kUnroll == 0);

  __shared__ LowMRoutes s;

  int const tid = threadIdx.x;
  int const warp = tid >> 5;
  int const lane = tid & 31;
  int const grp = lane >> 2;
  int const tid_g = lane & 3;
  int const warps = blockDim.x >> 5;

  device::PDLWaitPrimary<true>();
  if (flags & 1) device::PDLTriggerSecondary<true>();

  if constexpr (!kDirect) {
    if (warp == 0) group_lowm_routes(ids, tokens, num_experts, s, lane);
    __syncthreads();
  }

  // Keep the direct unit count as a runtime value so ptxas does not sink the
  // staged weight loads to their uses.
  int const total = (kDirect ? tokens * kTopK : s.units) * kBlocks;
  int const passes = total > kOnePassUnits ? 2 : 1;
  int const first = (blockIdx.x * warps + warp) * passes;
  int const last = min(first + passes, total);
  bool const has_token = grp < tokens;
  __nv_bfloat16 const* const x_row = x + int64_t(has_token ? grp : 0) * kH + tid_g * 8;

  for (int unit = first; unit < last; ++unit) {
    int const u = unit / kBlocks;
    int const block = unit - u * kBlocks;
    int const expert = kDirect ? load_expert(ids + u, num_experts) : s.unit_expert[u];
    if (expert < 0) continue;
    __nv_bfloat16 const* const gate0 = w13 + (int64_t(expert) * (2 * kI) + block * 16 + grp) * kH + tid_g * 8;
    __nv_bfloat16 const* const gate1 = gate0 + 8 * kH;
    __nv_bfloat16 const* const up0 = gate0 + int64_t(kI) * kH;
    __nv_bfloat16 const* const up1 = up0 + 8 * kH;

    float cg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float cu[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int step = 0; step < kSteps; step += kUnroll) {
      uint4 g0[kUnroll], g1[kUnroll], u0[kUnroll], u1[kUnroll], xb[kUnroll];
#pragma unroll
      for (int i = 0; i < kUnroll; ++i) {
        int const k = (step + i) * 32;
        g0[i] = load_weight<kPolicy>(gate0 + k);
        g1[i] = load_weight<kPolicy>(gate1 + k);
        u0[i] = load_weight<kPolicy>(up0 + k);
        u1[i] = load_weight<kPolicy>(up1 + k);
        xb[i] = has_token ? load_vector(x_row + k) : make_uint4(0, 0, 0, 0);
      }
#pragma unroll
      for (int i = 0; i < kUnroll; ++i) {
        uint32_t b0_0, b1_0, b0_1, b1_1;
        uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
        transpose_4x4(xb[i], tid_g, b0_0, b1_0, b0_1, b1_1);
        transpose_4x4(g0[i], tid_g, a0_0, a2_0, a0_1, a2_1);
        transpose_4x4(g1[i], tid_g, a1_0, a3_0, a1_1, a3_1);
        mma_bf16_m16n8k16(cg, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
        mma_bf16_m16n8k16(cg, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
        transpose_4x4(u0[i], tid_g, a0_0, a2_0, a0_1, a2_1);
        transpose_4x4(u1[i], tid_g, a1_0, a3_0, a1_1, a3_1);
        mma_bf16_m16n8k16(cu, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
        mma_bf16_m16n8k16(cu, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
      }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int const token = tid_g * 2 + (i & 1);
      if (token < tokens) {
        int const route = kDirect ? u : s.unit_route[u][token];
        if (route >= 0) {
          float const gate = __bfloat162float(__float2bfloat16_rn(cg[i]));
          float const up = __bfloat162float(__float2bfloat16_rn(cu[i]));
          act[int64_t(route) * kI + block * 16 + grp + (i >> 1) * 8] =
              __float2bfloat16_rn(device::activation::silu<true>(gate) * up);
        }
      }
    }
  }
}

template <int kH, int kI, int kUnroll, int kPolicy, bool kDirect>
__global__ void down_combine_lowm_kernel(
    __nv_bfloat16 const* __restrict__ act,
    int const* __restrict__ ids,
    float const* __restrict__ weights,
    __nv_bfloat16 const* __restrict__ w2,
    __nv_bfloat16* __restrict__ out,
    int tokens,
    int num_experts,
    int flags) {
  constexpr int kSteps = kI / 32;
  static_assert(kI % 32 == 0 && kH % 16 == 0 && kSteps % kUnroll == 0);

  __shared__ LowMRoutes s;
  __shared__ float s_weight[kLowMMaxRoutes];
  __shared__ __nv_bfloat16 s_route[kLowMMaxRoutes][16];

  int const tid = threadIdx.x;
  int const warp = tid >> 5;
  int const lane = tid & 31;
  int const grp = lane >> 2;
  int const tid_g = lane & 3;
  int const routes = tokens * kTopK;
  int const warps = blockDim.x >> 5;

  device::PDLWaitPrimary<true>();
  if (flags & 2) device::PDLTriggerSecondary<true>();

  if constexpr (!kDirect) {
    if (warp == 0) {
      group_lowm_routes(ids, tokens, num_experts, s, lane);
      if (lane < routes) s_weight[lane] = weights[lane];
    }
    __syncthreads();
  }

  int const row = blockIdx.x * 16;
  int const units = kDirect ? tokens * kTopK : s.units;
  int const passes = (units + warps - 1) / warps;
  int const last = min(warp * passes + passes, units);
  for (int u = warp * passes; u < last; ++u) {
    int const expert = kDirect ? load_expert(ids + u, num_experts) : s.unit_expert[u];
    if (expert < 0) continue;
    __nv_bfloat16 const* const w0 = w2 + (int64_t(expert) * kH + row + grp) * kI + tid_g * 8;
    __nv_bfloat16 const* const w1 = w0 + 8 * kI;
    int const column = kDirect ? (grp == 0 ? u : -1) : (grp < kLowMMaxTokens ? s.unit_route[u][grp] : -1);
    float const unit_weight = kDirect ? weights[u] : 0.0f;
    __nv_bfloat16 const* const a_row = act + int64_t(column < 0 ? 0 : column) * kI + tid_g * 8;

    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int step = 0; step < kSteps; step += kUnroll) {
      uint4 r0[kUnroll], r1[kUnroll], ab[kUnroll];
#pragma unroll
      for (int i = 0; i < kUnroll; ++i) {
        int const k = (step + i) * 32;
        r0[i] = load_weight<kPolicy>(w0 + k);
        r1[i] = load_weight<kPolicy>(w1 + k);
        ab[i] = column >= 0 ? load_vector(a_row + k) : make_uint4(0, 0, 0, 0);
      }
#pragma unroll
      for (int i = 0; i < kUnroll; ++i) {
        uint32_t b0_0, b1_0, b0_1, b1_1;
        uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
        transpose_4x4(ab[i], tid_g, b0_0, b1_0, b0_1, b1_1);
        transpose_4x4(r0[i], tid_g, a0_0, a2_0, a0_1, a2_1);
        transpose_4x4(r1[i], tid_g, a1_0, a3_0, a1_1, a3_1);
        mma_bf16_m16n8k16(c, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
        mma_bf16_m16n8k16(c, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
      }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int const token = tid_g * 2 + (i & 1);
      if (token < tokens) {
        int const route = kDirect ? u : s.unit_route[u][token];
        if (route >= 0) {
          float const weight = kDirect ? unit_weight : s_weight[route];
          s_route[route][grp + (i >> 1) * 8] = __float2bfloat16_rn(__fmul_rn(c[i], weight));
        }
      }
    }
  }
  __syncthreads();

  if (tid < tokens * 16) {
    int const token = tid >> 4;
    int const r = tid & 15;
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < kTopK; ++j) {
      if (is_routed(ids[token * kTopK + j], num_experts))
        sum = __fadd_rn(sum, __bfloat162float(s_route[token * kTopK + j][r]));
    }
    out[int64_t(token) * kH + row + r] = __float2bfloat16_rn(sum);
  }
}

// --- Verify-width (5..16 tokens) kernels ---

template <int kH, int kI, int kUnroll, int kPolicy, int kPanels>
__global__ void gate_up_act_verify_kernel(
    __nv_bfloat16 const* __restrict__ x,
    int const* __restrict__ ids,
    __nv_bfloat16 const* __restrict__ w13,
    __nv_bfloat16* __restrict__ act,
    int tokens,
    int num_experts,
    int warp_limit,
    int flags) {
  constexpr int kSteps = kH / 32;
  constexpr int kBlocks = kI / 16;
  static_assert(kH % 32 == 0 && kI % 16 == 0 && kSteps % kUnroll == 0);
  static_assert(kPanels >= 1 && kPanels <= kMaxPanels);

  int const lane = threadIdx.x;
  int const grp = lane >> 2;
  int const tid_g = lane & 3;

  device::PDLWaitPrimary<true>();
  if (flags & 1) device::PDLTriggerSecondary<true>();

  VerifyRoutes<kPanels> r;
  load_verify_routes(ids, tokens, num_experts, lane, r);

  int const total = r.units * kBlocks;
  // Every route dropped: nothing to compute; down_combine writes the zero output.
  if (total == 0) return;
  int const passes = (total + warp_limit - 1) / warp_limit;
  int const active = (total + passes - 1) / passes;
  int const cta = blockIdx.x;

  __nv_bfloat16 const* x_row[kPanels];
  bool has_token[kPanels];
#pragma unroll
  for (int p = 0; p < kPanels; ++p) {
    int const token = p * kPanelTokens + grp;
    has_token[p] = token < tokens;
    x_row[p] = x + int64_t(has_token[p] ? token : 0) * kH + tid_g * 8;
  }

  for (int unit = cta; cta < active && unit < total; unit += active) {
    int const u = unit / kBlocks;
    int const block = unit - u * kBlocks;
    int const expert = verify_unit_expert(r, u, lane);
    uint64_t hit[kPanels];
    match_verify_routes(r, expert, hit);
    __nv_bfloat16 const* const gate0 = w13 + (int64_t(expert) * (2 * kI) + block * 16 + grp) * kH + tid_g * 8;
    __nv_bfloat16 const* const gate1 = gate0 + 8 * kH;
    __nv_bfloat16 const* const up0 = gate0 + int64_t(kI) * kH;
    __nv_bfloat16 const* const up1 = up0 + 8 * kH;

    float cg[kPanels][4];
    float cu[kPanels][4];
#pragma unroll
    for (int p = 0; p < kPanels; ++p) {
#pragma unroll
      for (int i = 0; i < 4; ++i)
        cg[p][i] = cu[p][i] = 0.0f;
    }

    for (int step = 0; step < kSteps; step += kUnroll) {
      uint4 g0[kUnroll], g1[kUnroll], u0[kUnroll], u1[kUnroll], xb[kPanels][kUnroll];
#pragma unroll
      for (int i = 0; i < kUnroll; ++i) {
        int const k = (step + i) * 32;
        g0[i] = load_weight<kPolicy>(gate0 + k);
        g1[i] = load_weight<kPolicy>(gate1 + k);
        u0[i] = load_weight<kPolicy>(up0 + k);
        u1[i] = load_weight<kPolicy>(up1 + k);
#pragma unroll
        for (int p = 0; p < kPanels; ++p) {
          xb[p][i] = has_token[p] ? load_vector(x_row[p] + k) : make_uint4(0, 0, 0, 0);
        }
      }
#pragma unroll
      for (int i = 0; i < kUnroll; ++i) {
        uint32_t g[2][4], w[2][4];
        transpose_4x4(g0[i], tid_g, g[0][0], g[0][2], g[1][0], g[1][2]);
        transpose_4x4(g1[i], tid_g, g[0][1], g[0][3], g[1][1], g[1][3]);
        transpose_4x4(u0[i], tid_g, w[0][0], w[0][2], w[1][0], w[1][2]);
        transpose_4x4(u1[i], tid_g, w[0][1], w[0][3], w[1][1], w[1][3]);
#pragma unroll
        for (int p = 0; p < kPanels; ++p) {
          uint32_t b[2][2];
          transpose_4x4(xb[p][i], tid_g, b[0][0], b[0][1], b[1][0], b[1][1]);
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            mma_bf16_m16n8k16(cg[p], g[h][0], g[h][1], g[h][2], g[h][3], b[h][0], b[h][1]);
          }
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            mma_bf16_m16n8k16(cu[p], w[h][0], w[h][1], w[h][2], w[h][3], b[h][0], b[h][1]);
          }
        }
      }
    }

#pragma unroll
    for (int p = 0; p < kPanels; ++p) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        int const route = panel_route(hit[p], p, tid_g * 2 + (i & 1));
        if (route >= 0) {
          float const gate = __bfloat162float(__float2bfloat16_rn(cg[p][i]));
          float const up = __bfloat162float(__float2bfloat16_rn(cu[p][i]));
          act[int64_t(route) * kI + block * 16 + grp + (i >> 1) * 8] =
              __float2bfloat16_rn(device::activation::silu<true>(gate) * up);
        }
      }
    }
  }
}

template <int kH, int kI, int kUnroll, int kPolicy, int kPanels>
__global__ void down_combine_verify_kernel(
    __nv_bfloat16 const* __restrict__ act,
    int const* __restrict__ ids,
    float const* __restrict__ weights,
    __nv_bfloat16 const* __restrict__ w2,
    __nv_bfloat16* __restrict__ out,
    int tokens,
    int num_experts,
    int flags) {
  constexpr int kSteps = kI / 32;
  static_assert(kI % 32 == 0 && kH % 16 == 0 && kSteps % kUnroll == 0);
  static_assert(kPanels >= 1 && kPanels <= kMaxPanels);

  __shared__ __nv_bfloat16 s_route[kPanels * kPanelTokens * kTopK][16];

  int const tid = threadIdx.x;
  int const warp = tid >> 5;
  int const lane = tid & 31;
  int const grp = lane >> 2;
  int const tid_g = lane & 3;
  int const warps = blockDim.x >> 5;

  device::PDLWaitPrimary<true>();
  if (flags & 2) device::PDLTriggerSecondary<true>();

  VerifyRoutes<kPanels> r;
  load_verify_routes(ids, tokens, num_experts, lane, r);

  int const row = blockIdx.x * 16;
  int const passes = (r.units + warps - 1) / warps;
  int const last = min(warp * passes + passes, r.units);
  for (int u = warp * passes; u < last; ++u) {
    int const expert = verify_unit_expert(r, u, lane);
    uint64_t hit[kPanels];
    match_verify_routes(r, expert, hit);
    __nv_bfloat16 const* const w0 = w2 + (int64_t(expert) * kH + row + grp) * kI + tid_g * 8;
    __nv_bfloat16 const* const w1 = w0 + 8 * kI;
    __nv_bfloat16 const* a_row[kPanels];
    bool has_column[kPanels];
#pragma unroll
    for (int p = 0; p < kPanels; ++p) {
      int const column = panel_route(hit[p], p, grp);
      has_column[p] = column >= 0;
      a_row[p] = act + int64_t(has_column[p] ? column : 0) * kI + tid_g * 8;
    }

    float c[kPanels][4];
#pragma unroll
    for (int p = 0; p < kPanels; ++p) {
#pragma unroll
      for (int i = 0; i < 4; ++i)
        c[p][i] = 0.0f;
    }
    for (int step = 0; step < kSteps; step += kUnroll) {
      uint4 r0[kUnroll], r1[kUnroll], ab[kPanels][kUnroll];
#pragma unroll
      for (int i = 0; i < kUnroll; ++i) {
        int const k = (step + i) * 32;
        r0[i] = load_weight<kPolicy>(w0 + k);
        r1[i] = load_weight<kPolicy>(w1 + k);
#pragma unroll
        for (int p = 0; p < kPanels; ++p) {
          ab[p][i] = has_column[p] ? load_vector(a_row[p] + k) : make_uint4(0, 0, 0, 0);
        }
      }
#pragma unroll
      for (int i = 0; i < kUnroll; ++i) {
        uint32_t a[2][4];
        transpose_4x4(r0[i], tid_g, a[0][0], a[0][2], a[1][0], a[1][2]);
        transpose_4x4(r1[i], tid_g, a[0][1], a[0][3], a[1][1], a[1][3]);
#pragma unroll
        for (int p = 0; p < kPanels; ++p) {
          uint32_t b[2][2];
          transpose_4x4(ab[p][i], tid_g, b[0][0], b[0][1], b[1][0], b[1][1]);
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            mma_bf16_m16n8k16(c[p], a[h][0], a[h][1], a[h][2], a[h][3], b[h][0], b[h][1]);
          }
        }
      }
    }

#pragma unroll
    for (int p = 0; p < kPanels; ++p) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        int const route = panel_route(hit[p], p, tid_g * 2 + (i & 1));
        if (route >= 0) {
          s_route[route][grp + (i >> 1) * 8] = __float2bfloat16_rn(__fmul_rn(c[p][i], weights[route]));
        }
      }
    }
  }
  __syncthreads();

  for (int item = tid; item < tokens * 16; item += blockDim.x) {
    int const token = item >> 4;
    int const o = item & 15;
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < kTopK; ++j) {
      if (is_routed(ids[token * kTopK + j], num_experts))
        sum = __fadd_rn(sum, __bfloat162float(s_route[token * kTopK + j][o]));
    }
    out[int64_t(token) * kH + row + o] = __float2bfloat16_rn(sum);
  }
}

// --- Host launchers ---

template <int kH, int kI, int kUnrollOne, int kUnrollMany, int kPolicy>
inline void gate_up_act_lowm(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView w13,
    tvm::ffi::TensorView act,
    int64_t flags) {
  using host::TensorMatcher;
  host::SymbolicDevice dev;
  dev.set_options<kDLCUDA>();
  host::SymbolicSize rows{"tokens"};
  host::SymbolicSize experts{"experts"};
  TensorMatcher({rows, kH}).with_dtype<__nv_bfloat16>().with_device(dev).ensure_alignment(16).verify(x);
  host::RuntimeCheck(rows.unwrap() > 0 && rows.unwrap() <= kLowMMaxTokens, "unsupported routed token count");
  int const tokens = static_cast<int>(rows.unwrap());
  TensorMatcher({tokens, kTopK}).with_dtype<int32_t>().with_device(dev).ensure_alignment(4).verify(ids);
  TensorMatcher({experts, 2 * kI, kH}).with_dtype<__nv_bfloat16>().with_device(dev).ensure_alignment(16).verify(w13);
  host::RuntimeCheck(experts.unwrap() > 0 && experts.unwrap() <= kMaxExperts, "unsupported expert count");
  int const num_experts = static_cast<int>(experts.unwrap());
  TensorMatcher({tokens * kTopK, kI}).with_dtype<__nv_bfloat16>().with_device(dev).ensure_alignment(16).verify(act);
  int const units = tokens * kTopK * (kI / 16);
  int const grid = units <= kOnePassUnits ? units : std::max(kOnePassUnits, units / 2);
  host::LaunchKernel(grid, 32, x.device())
      .enable_pdl(true)(
          tokens == 1 ? gate_up_act_lowm_kernel<kH, kI, kUnrollOne, kPolicy, true>
                      : gate_up_act_lowm_kernel<kH, kI, kUnrollMany, kPolicy, false>,
          static_cast<__nv_bfloat16 const*>(x.data_ptr()),
          static_cast<int const*>(ids.data_ptr()),
          static_cast<__nv_bfloat16 const*>(w13.data_ptr()),
          static_cast<__nv_bfloat16*>(act.data_ptr()),
          tokens,
          num_experts,
          static_cast<int>(flags));
}

template <int kH, int kI, int kUnroll, int kPolicy>
inline void down_combine_lowm(
    tvm::ffi::TensorView act,
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView weights,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView out,
    int64_t warps,
    int64_t flags) {
  using host::TensorMatcher;
  host::SymbolicDevice dev;
  dev.set_options<kDLCUDA>();
  host::SymbolicSize rows{"tokens"};
  host::SymbolicSize experts{"experts"};
  TensorMatcher({rows, kH}).with_dtype<__nv_bfloat16>().with_device(dev).ensure_alignment(2).verify(out);
  host::RuntimeCheck(
      rows.unwrap() > 0 && rows.unwrap() <= kLowMMaxTokens && warps >= 2 && warps <= 8,
      "unsupported routed token or warp count");
  int const tokens = static_cast<int>(rows.unwrap());
  TensorMatcher({tokens, kTopK}).with_dtype<int32_t>().with_device(dev).ensure_alignment(4).verify(ids);
  TensorMatcher({tokens, kTopK}).with_dtype<float>().with_device(dev).ensure_alignment(4).verify(weights);
  TensorMatcher({experts, kH, kI}).with_dtype<__nv_bfloat16>().with_device(dev).ensure_alignment(16).verify(w2);
  host::RuntimeCheck(experts.unwrap() > 0 && experts.unwrap() <= kMaxExperts, "unsupported expert count");
  int const num_experts = static_cast<int>(experts.unwrap());
  TensorMatcher({tokens * kTopK, kI}).with_dtype<__nv_bfloat16>().with_device(dev).ensure_alignment(16).verify(act);
  host::LaunchKernel(kH / 16, static_cast<int>(warps * 32), out.device())
      .enable_pdl(true)(
          tokens == 1 ? down_combine_lowm_kernel<kH, kI, kUnroll, kPolicy, true>
                      : down_combine_lowm_kernel<kH, kI, kUnroll, kPolicy, false>,
          static_cast<__nv_bfloat16 const*>(act.data_ptr()),
          static_cast<int const*>(ids.data_ptr()),
          static_cast<float const*>(weights.data_ptr()),
          static_cast<__nv_bfloat16 const*>(w2.data_ptr()),
          static_cast<__nv_bfloat16*>(out.data_ptr()),
          tokens,
          num_experts,
          static_cast<int>(flags));
}

template <int kH, int kI, int kUnroll, int kPolicy>
inline void gate_up_act_verify(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView w13,
    tvm::ffi::TensorView act,
    int64_t warp_limit,
    int64_t flags) {
  using host::TensorMatcher;
  host::SymbolicDevice dev;
  dev.set_options<kDLCUDA>();
  host::SymbolicSize rows{"tokens"};
  host::SymbolicSize experts{"experts"};
  TensorMatcher({rows, kH}).with_dtype<__nv_bfloat16>().with_device(dev).ensure_alignment(16).verify(x);
  host::RuntimeCheck(
      rows.unwrap() > 0 && rows.unwrap() <= kVerifyMaxTokens && warp_limit > 0 && warp_limit <= 4096,
      "unsupported routed token count or warp limit");
  int const tokens = static_cast<int>(rows.unwrap());
  TensorMatcher({tokens, kTopK}).with_dtype<int32_t>().with_device(dev).ensure_alignment(4).verify(ids);
  TensorMatcher({experts, 2 * kI, kH}).with_dtype<__nv_bfloat16>().with_device(dev).ensure_alignment(16).verify(w13);
  host::RuntimeCheck(experts.unwrap() > 0 && experts.unwrap() <= kMaxExperts, "unsupported expert count");
  int const num_experts = static_cast<int>(experts.unwrap());
  TensorMatcher({tokens * kTopK, kI}).with_dtype<__nv_bfloat16>().with_device(dev).ensure_alignment(16).verify(act);
  int const grid = std::min(static_cast<int>(warp_limit), tokens * kTopK * (kI / 16));
  host::LaunchKernel(grid, 32, x.device())
      .enable_pdl(true)(
          tokens > kPanelTokens ? gate_up_act_verify_kernel<kH, kI, kUnroll, kPolicy, 2>
                                : gate_up_act_verify_kernel<kH, kI, kUnroll, kPolicy, 1>,
          static_cast<__nv_bfloat16 const*>(x.data_ptr()),
          static_cast<int const*>(ids.data_ptr()),
          static_cast<__nv_bfloat16 const*>(w13.data_ptr()),
          static_cast<__nv_bfloat16*>(act.data_ptr()),
          tokens,
          num_experts,
          static_cast<int>(warp_limit),
          static_cast<int>(flags));
}

template <int kH, int kI, int kUnroll, int kPolicy>
inline void down_combine_verify(
    tvm::ffi::TensorView act,
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView weights,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView out,
    int64_t warps,
    int64_t flags) {
  using host::TensorMatcher;
  host::SymbolicDevice dev;
  dev.set_options<kDLCUDA>();
  host::SymbolicSize rows{"tokens"};
  host::SymbolicSize experts{"experts"};
  TensorMatcher({rows, kH}).with_dtype<__nv_bfloat16>().with_device(dev).ensure_alignment(2).verify(out);
  host::RuntimeCheck(
      rows.unwrap() > 0 && rows.unwrap() <= kVerifyMaxTokens && warps >= 1 && warps <= 16,
      "unsupported routed token or warp count");
  int const tokens = static_cast<int>(rows.unwrap());
  TensorMatcher({tokens, kTopK}).with_dtype<int32_t>().with_device(dev).ensure_alignment(4).verify(ids);
  TensorMatcher({tokens, kTopK}).with_dtype<float>().with_device(dev).ensure_alignment(4).verify(weights);
  TensorMatcher({experts, kH, kI}).with_dtype<__nv_bfloat16>().with_device(dev).ensure_alignment(16).verify(w2);
  host::RuntimeCheck(experts.unwrap() > 0 && experts.unwrap() <= kMaxExperts, "unsupported expert count");
  int const num_experts = static_cast<int>(experts.unwrap());
  TensorMatcher({tokens * kTopK, kI}).with_dtype<__nv_bfloat16>().with_device(dev).ensure_alignment(16).verify(act);
  host::LaunchKernel(kH / 16, static_cast<int>(warps * 32), out.device())
      .enable_pdl(true)(
          tokens > kPanelTokens ? down_combine_verify_kernel<kH, kI, kUnroll, kPolicy, 2>
                                : down_combine_verify_kernel<kH, kI, kUnroll, kPolicy, 1>,
          static_cast<__nv_bfloat16 const*>(act.data_ptr()),
          static_cast<int const*>(ids.data_ptr()),
          static_cast<float const*>(weights.data_ptr()),
          static_cast<__nv_bfloat16 const*>(w2.data_ptr()),
          static_cast<__nv_bfloat16*>(out.data_ptr()),
          tokens,
          num_experts,
          static_cast<int>(flags));
}

}  // namespace sglang::routed_bf16_sm120
