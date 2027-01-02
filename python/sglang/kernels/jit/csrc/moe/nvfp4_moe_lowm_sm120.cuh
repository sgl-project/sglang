// SPDX-License-Identifier: Apache-2.0
// SM120 routed NVFP4 MoE for 1..8 tokens on Marlin-repacked experts (W4A16),
// specialized for hidden 2048, intermediate 512, top-8.
//
// gate_up: one CTA per (routed expert, 64-column gate/up tile pair); its warps
//   split K, sum in warp order through shared memory and write
//   bf16(silu(bf16(gate)) * bf16(up)) for the expert's routed rows.
// down:    one warp per (routed expert, 64-column tile), PDL-launched as gate_up's
//   CTAs finish; writes bf16(bf16(y) * w) per route.
// sum:     out[m] = bf16(sum_k routed[m, k]) in k order.
// Routing metadata comes straight from topk_ids. A lane's 16-byte word of a
// Marlin 16 (k) x 64 (n) tile is an mma.m16n8k16 A fragment of the transposed
// tile; routed rows are the B operand.

#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <algorithm>
#include <cstdint>
#include <cuda_bf16.h>

namespace sglang::nvfp4_moe_lowm {

namespace {

constexpr int kHidden = 2048;
constexpr int kInter = 512;
constexpr int kTopK = 8;
constexpr int kMaxTokens = 8;
constexpr int kMaxRoutes = kMaxTokens * kTopK;
constexpr int kTileN = 64;
constexpr int kTileK = 16;
constexpr int kTileWords = kTileN * kTileK / 8;
constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;
constexpr uint32_t kFull = 0xffffffffu;

constexpr int kUpNTiles = 2 * kInter / kTileN;
constexpr int kUpKTiles = kHidden / kTileK;
constexpr int kPairs = kInter / kTileN;
constexpr int kDownNTiles = kHidden / kTileN;
constexpr int kDownKTiles = kInter / kTileK;
constexpr int64_t kUpExpertWords = static_cast<int64_t>(kUpKTiles) * kUpNTiles * kTileWords;
constexpr int64_t kDownExpertWords = static_cast<int64_t>(kDownKTiles) * kDownNTiles * kTileWords;
// Marlin's processed NVFP4 global scale is the true one times 2^119; the e2m1 and
// scale bit tricks below leave products at 2^-8.
constexpr float kGlobalToOut = 0x1p-111f;

__device__ __forceinline__ uint32_t bf16x2_mul(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}

__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <int kShift>
__device__ __forceinline__ uint32_t e2m1_pair(uint32_t q) {
  uint32_t sign = kShift ? (q << kShift) & 0x80008000u : q & 0x80008000u;
  uint32_t magnitude = (kShift <= 6 ? q >> (6 - kShift) : q << (kShift - 6)) & 0x01C001C0u;
  return sign | magnitude;
}

template <int kByte>
__device__ __forceinline__ uint32_t nvfp4_scale(uint32_t word) {
  return __byte_perm(word, 0, 0x4040 | (kByte << 8) | kByte) * 16u + 0x6F806F80u;
}

__device__ __forceinline__ void fragments(const uint4& q, const uint2& s, uint32_t (&a)[4][4]) {
  uint32_t const qw[4] = {q.x, q.y, q.z, q.w};
  uint32_t const sw[2] = {s.x, s.y};
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    uint32_t s_lo, s_hi;
    if (w & 1) {
      s_lo = nvfp4_scale<1>(sw[w >> 1]);
      s_hi = nvfp4_scale<3>(sw[w >> 1]);
    } else {
      s_lo = nvfp4_scale<0>(sw[w >> 1]);
      s_hi = nvfp4_scale<2>(sw[w >> 1]);
    }
    a[w][0] = bf16x2_mul(e2m1_pair<12>(qw[w]), s_lo);
    a[w][1] = bf16x2_mul(e2m1_pair<4>(qw[w]), s_hi);
    a[w][2] = bf16x2_mul(e2m1_pair<8>(qw[w]), s_lo);
    a[w][3] = bf16x2_mul(e2m1_pair<0>(qw[w]), s_hi);
  }
}

__device__ __forceinline__ uint4 ldg_weight(const uint32_t* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
}

__device__ __forceinline__ uint2 ldg_scale(const uint8_t* p) {
  uint2 r;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
  return r;
}

__device__ __forceinline__ void prefetch_l2(const void* p) {
  asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
}

// An id outside [0, num_experts) is a dropped route (-1 marks padding): it gets no
// slot and adds zero to its token.
__device__ __forceinline__ bool is_routed(int id, int num_experts) {
  return static_cast<unsigned>(id) < static_cast<unsigned>(num_experts);
}

// Routed experts in ascending id order: slot -> expert, routes (token * 8 + k),
// sized for kTok tokens.
template <int kTok>
struct Routing {
  static constexpr int kRoutes = kTok * kTopK;
  int slots;
  int expert[kRoutes];
  int count[kRoutes];
  int route[kRoutes][kTok];
  int slot_of[kRoutes];
  int row_of[kRoutes];
};

// Warp 0 fills the table for up to 32 routes.
template <int kTok>
__device__ __forceinline__ void build_routing_warp(const int* topk_ids, int routes, int num_experts, Routing<kTok>& r) {
  int const lane = threadIdx.x & 31;
  int const raw = lane < routes ? topk_ids[lane] : -1;
  bool const valid = is_routed(raw, num_experts);
  int const id = valid ? raw : 0x7fffffff;
  unsigned const same = __match_any_sync(kFull, id);
  bool const first = valid && (__ffs(same) - 1) == lane;
  int rank = 0;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    int const other = device::warp::broadcast(id, j);
    bool const other_first = device::warp::broadcast(first, j);
    rank += (other_first && other < id) ? 1 : 0;
  }
  int const pos = __popc(same & ((1u << lane) - 1u));
  if (first) {
    r.expert[rank] = id;
    r.count[rank] = __popc(same);
  }
  if (valid) {
    r.route[rank][pos] = lane;
    r.slot_of[lane] = rank;
    r.row_of[lane] = pos;
  }
  unsigned const firsts = __ballot_sync(kFull, first);
  if (lane == 0) r.slots = __popc(firsts);
}

// Fills the shared routing table; the whole CTA calls it and it syncs. Past 32
// routes every thread takes one route (routes <= blockDim.x).
template <int kTok>
__device__ __forceinline__ void
build_routing(const int* topk_ids, int routes, int num_experts, Routing<kTok>& r, int* s_ids, int* s_first) {
  if (routes <= 32) {
    if (threadIdx.x < 32) build_routing_warp(topk_ids, routes, num_experts, r);
    __syncthreads();
    return;
  }
  int const i = threadIdx.x;
  int const raw = i < routes ? topk_ids[i] : -1;
  bool const valid = is_routed(raw, num_experts);
  int const id = valid ? raw : 0x7fffffff;
  if (i < Routing<kTok>::kRoutes) s_ids[i] = id;
  __syncthreads();
  int pos = 0;
  if (valid) {
    for (int j = 0; j < i; ++j)
      pos += s_ids[j] == id ? 1 : 0;
  }
  if (i < Routing<kTok>::kRoutes) s_first[i] = valid && pos == 0;
  __syncthreads();
  if (valid) {
    int rank = 0, count = 0;
    for (int j = 0; j < routes; ++j) {
      rank += (s_first[j] && s_ids[j] < id) ? 1 : 0;
      count += s_ids[j] == id ? 1 : 0;
    }
    if (pos == 0) {
      r.expert[rank] = id;
      r.count[rank] = count;
    }
    r.route[rank][pos] = i;
    r.slot_of[i] = rank;
    r.row_of[i] = pos;
  }
  if (i == 0) {
    int slots = 0;
    for (int j = 0; j < routes; ++j)
      slots += s_first[j];
    r.slots = slots;
  }
  __syncthreads();
}

__device__ __forceinline__ float bf16_round(float v) {
  return __bfloat162float(__float2bfloat16_rn(v));
}

}  // namespace

// One CTA per (routed expert, 64-column gate/up tile pair); its warps split K and
// reduce through shared memory in warp order.
// 16 warps up to 4 tokens, 8 warps past that: the shared reduction stays at 32 KB.
template <int kUpWarps, int kTok>
__global__ void __launch_bounds__(kUpWarps * 32) gate_up_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int* __restrict__ topk_ids,
    const uint32_t* __restrict__ weight,
    const uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ global_scale,
    __nv_bfloat16* __restrict__ act,
    int tokens,
    int num_experts) {
  __shared__ Routing<kTok> r;
  __shared__ int s_ids[Routing<kTok>::kRoutes], s_first[Routing<kTok>::kRoutes];
  __shared__ float red[kUpWarps][kTok][2 * kTileN];
  int const lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int const g = lane >> 2, t = lane & 3;
  device::PDLWaitPrimary<true>();
  build_routing(topk_ids, tokens * kTopK, num_experts, r, s_ids, s_first);

  int const slot = blockIdx.x / kPairs, pair = blockIdx.x % kPairs;
  if (slot >= r.slots) return;
  int const expert = r.expert[slot];
  int const count = r.count[slot];
  constexpr int per = kUpKTiles / kUpWarps;
  int const k0 = warp * per;

  const uint32_t* w_gate =
      weight + expert * kUpExpertWords + (static_cast<int64_t>(k0) * kUpNTiles + pair) * kTileWords + lane * 4;
  const uint32_t* w_up = w_gate + kPairs * kTileWords;
  const uint8_t* s_gate =
      scales + (static_cast<int64_t>(expert) * kUpKTiles + k0) * (2 * kInter) + pair * kTileN + g * 8;
  const uint8_t* s_up = s_gate + kInter;
  int const token = g < count ? r.route[slot][g] / kTopK : -1;
  const __nv_bfloat16* xrow = x + (token >= 0 ? token : 0) * kHidden + k0 * kTileK + 2 * t;

  float acc_g[4][4] = {}, acc_u[4][4] = {};
  constexpr int kBatch = 4;
#pragma unroll
  for (int kb = 0; kb < per; kb += kBatch) {
    uint4 qg[kBatch], qu[kBatch];
    uint2 sg[kBatch], su[kBatch];
    uint32_t b0[kBatch], b1[kBatch];
#pragma unroll
    for (int u = 0; u < kBatch; ++u) {
      int64_t const off = static_cast<int64_t>(kb + u) * kUpNTiles * kTileWords;
      qg[u] = ldg_weight(w_gate + off);
      qu[u] = ldg_weight(w_up + off);
      sg[u] = ldg_scale(s_gate + (kb + u) * (2 * kInter));
      su[u] = ldg_scale(s_up + (kb + u) * (2 * kInter));
      b0[u] = token >= 0 ? *reinterpret_cast<const uint32_t*>(xrow + (kb + u) * kTileK) : 0u;
      b1[u] = token >= 0 ? *reinterpret_cast<const uint32_t*>(xrow + (kb + u) * kTileK + 8) : 0u;
    }
#pragma unroll
    for (int u = 0; u < kBatch; ++u) {
      uint32_t a[4][4];
      fragments(qg[u], sg[u], a);
#pragma unroll
      for (int w = 0; w < 4; ++w)
        mma(acc_g[w], a[w], b0[u], b1[u]);
      fragments(qu[u], su[u], a);
#pragma unroll
      for (int w = 0; w < 4; ++w)
        mma(acc_u[w], a[w], b0[u], b1[u]);
    }
  }

#pragma unroll
  for (int w = 0; w < 4; ++w)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int const row = 2 * t + (i & 1);
      int const n = w * 16 + g + (i >= 2 ? 8 : 0);
      if (row < count) {
        red[warp][row][n] = acc_g[w][i];
        red[warp][row][kTileN + n] = acc_u[w][i];
      }
    }
  __syncthreads();

  float const scale = __bfloat162float(global_scale[expert]) * kGlobalToOut;
  for (int i = threadIdx.x; i < count * kTileN; i += kUpWarps * 32) {
    int const row = i / kTileN, n = i % kTileN;
    float gate = 0.0f, up = 0.0f;
#pragma unroll
    for (int w = 0; w < kUpWarps; ++w) {
      gate += red[w][row][n];
      up += red[w][row][kTileN + n];
    }
    gate = bf16_round(gate * scale);
    up = bf16_round(up * scale);
    float const silu = gate / (1.0f + expf(-gate));
    act[static_cast<int64_t>(r.route[slot][row]) * kInter + pair * kTileN + n] = __float2bfloat16_rn(silu * up);
  }
  // Triggered last: launched earlier, down's resident CTAs crowd this kernel off
  // the SMs (measured slower in the server).
  device::PDLTriggerSecondary<true>();
}

// One warp per (routed expert, 64-column tile); writes bf16(bf16(y) * w) per route.
template <int kTok>
__global__ void __launch_bounds__(kThreads) down_kernel(
    const __nv_bfloat16* __restrict__ act,
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint32_t* __restrict__ weight,
    const uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ global_scale,
    __nv_bfloat16* __restrict__ routed,
    int tokens,
    int num_experts) {
  __shared__ Routing<kTok> r;
  __shared__ int s_ids[Routing<kTok>::kRoutes], s_first[Routing<kTok>::kRoutes];
  int const lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int const g = lane >> 2, t = lane & 3;
  // topk_ids were complete before gate_up_kernel passed its own wait, and it
  // triggers this launch only after that.
  build_routing(topk_ids, tokens * kTopK, num_experts, r, s_ids, s_first);

  int const unit = blockIdx.x * kWarps + warp;
  bool const active = unit < r.slots * kDownNTiles;
  int const n_tile = unit % kDownNTiles;
  int const slot = active ? unit / kDownNTiles : 0;
  int expert = 0;
  int count = 0;
  const uint32_t* w = nullptr;
  const uint8_t* s = nullptr;
  if (active) {
    expert = r.expert[slot];
    count = r.count[slot];
    w = weight + expert * kDownExpertWords + n_tile * kTileWords;
    s = scales + static_cast<int64_t>(expert) * kDownKTiles * kHidden + n_tile * kTileN;
    for (int kt = lane >> 2; kt < kDownKTiles; kt += 8) {
      prefetch_l2(w + static_cast<int64_t>(kt) * kDownNTiles * kTileWords + (lane & 3) * 32);
      if ((lane & 3) == 0) prefetch_l2(s + kt * kHidden);
    }
  }
  device::PDLWaitPrimary<true>();
  device::PDLTriggerSecondary<true>();
  if (!active) return;

  int const route = g < count ? r.route[slot][g] : -1;
  const __nv_bfloat16* arow = act + (route >= 0 ? route : 0) * kInter + 2 * t;
  const uint32_t* wl = w + lane * 4;
  const uint8_t* sl = s + g * 8;
  float acc[4][4] = {};
  constexpr int kBatch = 8;
#pragma unroll 1
  for (int kb = 0; kb < kDownKTiles; kb += kBatch) {
    uint4 q[kBatch];
    uint2 sc[kBatch];
    uint32_t b0[kBatch], b1[kBatch];
#pragma unroll
    for (int u = 0; u < kBatch; ++u) {
      q[u] = ldg_weight(wl + static_cast<int64_t>(kb + u) * kDownNTiles * kTileWords);
      sc[u] = ldg_scale(sl + (kb + u) * kHidden);
      b0[u] = route >= 0 ? __ldcg(reinterpret_cast<const unsigned int*>(arow + (kb + u) * kTileK)) : 0u;
      b1[u] = route >= 0 ? __ldcg(reinterpret_cast<const unsigned int*>(arow + (kb + u) * kTileK + 8)) : 0u;
    }
#pragma unroll
    for (int u = 0; u < kBatch; ++u) {
      uint32_t a[4][4];
      fragments(q[u], sc[u], a);
#pragma unroll
      for (int ww = 0; ww < 4; ++ww)
        mma(acc[ww], a[ww], b0[u], b1[u]);
    }
  }

  float const scale = __bfloat162float(global_scale[expert]) * kGlobalToOut;
#pragma unroll
  for (int ww = 0; ww < 4; ++ww)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int const row = 2 * t + (i & 1);
      int const n = ww * 16 + g + (i >= 2 ? 8 : 0);
      if (row < count) {
        int const rt = r.route[slot][row];
        routed[static_cast<int64_t>(rt) * kHidden + n_tile * kTileN + n] =
            __float2bfloat16_rn(bf16_round(acc[ww][i] * scale) * topk_weights[rt]);
      }
    }
}

// out[m] = bf16(sum_k routed[m * 8 + k]) in k order; 8 columns per thread.
__global__ void __launch_bounds__(256) sum_kernel(
    const __nv_bfloat16* __restrict__ routed,
    const int* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ out,
    int num_experts) {
  int const m = blockIdx.y;
  int const col = (blockIdx.x * 256 + threadIdx.x) * 8;
  device::PDLWaitPrimary<true>();
  if (col >= kHidden) return;
  uint4 v[kTopK];
  bool used[kTopK];
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    used[k] = is_routed(topk_ids[m * kTopK + k], num_experts);
    v[k] = used[k]
               ? __ldcg(reinterpret_cast<const uint4*>(routed + static_cast<int64_t>(m * kTopK + k) * kHidden + col))
               : make_uint4(0, 0, 0, 0);
  }
  float sum[8] = {};
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    if (!used[k]) continue;
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v[k]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __bfloat1622float2(p[j]);
      sum[2 * j] += f.x;
      sum[2 * j + 1] += f.y;
    }
  }
  uint4 o;
  __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
  for (int j = 0; j < 4; ++j)
    op[j] = __floats2bfloat162_rn(sum[2 * j], sum[2 * j + 1]);
  *reinterpret_cast<uint4*>(out + static_cast<int64_t>(m) * kHidden + col) = o;
}

inline void
run(tvm::ffi::TensorView x,
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView topk_weights,
    tvm::ffi::TensorView w13,
    tvm::ffi::TensorView s13,
    tvm::ffi::TensorView g13,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView s2,
    tvm::ffi::TensorView g2,
    tvm::ffi::TensorView act,
    tvm::ffi::TensorView routed,
    tvm::ffi::TensorView out) {
  using namespace host;
  auto M = SymbolicSize{"tokens"};
  auto E = SymbolicSize{"num_experts"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({M, kHidden})  //
      .with_dtype<bf16_t>()
      .with_device(device)
      .ensure_alignment(4)
      .verify(x);
  TensorMatcher({M, kHidden})  //
      .with_dtype<bf16_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(out);
  TensorMatcher({M, kTopK})  //
      .with_dtype<int32_t>()
      .with_device(device)
      .verify(topk_ids);
  TensorMatcher({M, kTopK})  //
      .with_dtype<float>()
      .with_device(device)
      .verify(topk_weights);
  TensorMatcher({E, kUpKTiles, kUpNTiles * kTileWords})  //
      .with_dtype<int32_t, uint32_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(w13);
  TensorMatcher({E, kUpKTiles, 2 * kInter})  //
      .with_dtype<uint8_t, fp8_e4m3_t>()
      .with_device(device)
      .ensure_alignment(8)
      .verify(s13);
  TensorMatcher({E, kDownKTiles, kDownNTiles * kTileWords})  //
      .with_dtype<int32_t, uint32_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(w2);
  TensorMatcher({E, kDownKTiles, kHidden})  //
      .with_dtype<uint8_t, fp8_e4m3_t>()
      .with_device(device)
      .ensure_alignment(8)
      .verify(s2);
  TensorMatcher({E})  //
      .with_dtype<bf16_t>()
      .with_device(device)
      .verify(g13)
      .verify(g2);
  TensorMatcher({kMaxRoutes, kInter})  //
      .with_dtype<bf16_t>()
      .with_device(device)
      .ensure_alignment(4)
      .verify(act);
  TensorMatcher({kMaxRoutes, kHidden})  //
      .with_dtype<bf16_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(routed);

  const auto tokens = static_cast<int>(M.unwrap());
  const auto num_experts = static_cast<int>(E.unwrap());
  CHECK_HOST(tokens >= 1 && tokens <= kMaxTokens) << tokens;
  CHECK_HOST(num_experts >= 1) << num_experts;

  const auto slots = std::min(tokens * kTopK, num_experts);
  auto const dev = device.unwrap();
  auto const* ids = static_cast<const int*>(topk_ids.data_ptr());
  auto* actp = static_cast<__nv_bfloat16*>(act.data_ptr());
  bool const small = tokens <= 4;
  auto const gate_up = small ? gate_up_kernel<16, 4> : gate_up_kernel<8, 8>;
  LaunchKernel(slots * kPairs, (small ? 16 : 8) * 32, dev)
      .enable_pdl(true)(
          gate_up,
          static_cast<const __nv_bfloat16*>(x.data_ptr()),
          ids,
          static_cast<const uint32_t*>(w13.data_ptr()),
          static_cast<const uint8_t*>(s13.data_ptr()),
          static_cast<const __nv_bfloat16*>(g13.data_ptr()),
          actp,
          tokens,
          num_experts);
  LaunchKernel(div_ceil(slots * kDownNTiles, kWarps), kThreads, dev)
      .enable_pdl(true)(
          small ? down_kernel<4> : down_kernel<8>,
          static_cast<const __nv_bfloat16*>(actp),
          ids,
          static_cast<const float*>(topk_weights.data_ptr()),
          static_cast<const uint32_t*>(w2.data_ptr()),
          static_cast<const uint8_t*>(s2.data_ptr()),
          static_cast<const __nv_bfloat16*>(g2.data_ptr()),
          static_cast<__nv_bfloat16*>(routed.data_ptr()),
          tokens,
          num_experts);
  LaunchKernel(dim3(1, tokens), 256, dev)
      .enable_pdl(true)(
          sum_kernel,
          static_cast<const __nv_bfloat16*>(routed.data_ptr()),
          ids,
          static_cast<__nv_bfloat16*>(out.data_ptr()),
          num_experts);
}

}  // namespace sglang::nvfp4_moe_lowm
