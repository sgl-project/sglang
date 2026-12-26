// Decode routed + shared MoE for MXFP8 checkpoints on SM10x tensor cores. Two kernels chained with PDL, launched by
// one host call:
//   route_amax_kernel / route_fused_*: routing (permutation tables, counter reset) and 1x32 MXFP8 token quantization;
//   moe_kernel / moe_fused_shared_kernel (persistent): FC1 + activation, then FC2, writing the engine's
//       deferred-finalize rows (gemm2_out in a permuted row order + expanded_idx).
//
// Per expert, W13's rows are [up; gate] interleaved row by row and permuted within each 32-row block
// (srcToDstBlk32RowMap: block row 4 a + b goes to 8 b + a), W2's rows permuted the same way; their UE8M0 scales
// [E, rows, K / 32] are 128x4 atoms (block_scale_interleave), one 512-byte atom per 128 rows x K 128.
//
// Work: virtual experts v = (expert e, token chunk c of <= kBlockN tokens). FC1 item (v, j): 64 channels (128
// interleaved up/gate rows) x K H (H / 256 stages); FC2 item (v, j): two 128-row W2 tiles x K I (I / 128 stages).
//
// moe_kernel warp roles (256 threads): 0 producer (weight boxes and token/act tiles by TMA), 1 MMA issuer,
// 2 scheduler, 3 TMEM allocator + scale atom staging, 4-7 epilogue (one TMEM lane quadrant each).
#pragma once

#include "../mxfp4_interleaved/decode.cuh"
#include "../route_radix.cuh"
#include <array>

namespace sglang {

namespace device::fp8_block_moe {

using mxfp4_moe::kAtomBytes;
using mxfp4_moe::kInfoDepth;
using mxfp4_moe::kMaxM;
using mxfp4_moe::kMaxWords;
using mxfp4_moe::kRouteThreads;
using mxfp4_moe::kSmemBudget;
using mxfp4_moe::Ring;
using mxfp4_moe::route;
using mxfp4_moe::RouteParams;
using mxfp4_moe::VInfo;
namespace ptx = mxfp4_moe::ptx;
using tcgen05 = mxfp4_moe::tcgen05;

inline constexpr uint32_t kBoxTx = 128 * 128;  // a 128 x 128 e4m3 weight box

template <
    uint32_t kNumExperts_,
    uint32_t kTopK_,
    uint32_t kHidden_,
    uint32_t kInter_,
    uint32_t kBlockN_,
    bool kHasFusedShared_ = false>
struct Shape {
  static constexpr uint32_t kNumExperts = kNumExperts_;  // local experts
  static constexpr uint32_t kTopK = kTopK_;
  static constexpr uint32_t kHidden = kHidden_;
  static constexpr uint32_t kInter = kInter_;    // intermediate shard
  static constexpr uint32_t kBlockN = kBlockN_;  // tokens per virtual expert = MMA N
  static constexpr bool kHasFusedShared = kHasFusedShared_;
  static constexpr uint32_t kMaxRows = kMaxM * kTopK;
  static constexpr uint32_t kMaxTotalRows = kMaxRows + (kHasFusedShared ? kMaxM : 0u);
  static constexpr uint32_t kMaxV = kNumExperts + kMaxRows / kBlockN + (kHasFusedShared ? kMaxM / kBlockN : 0u);
  // counters (zeroed by the routing kernel): [0, kMaxV) FC1 items done per virtual expert, then FC1 and FC2 cursors
  static constexpr uint32_t kClaim1Word = kMaxV;
  static constexpr uint32_t kClaim2Word = kMaxV + 1;
  static constexpr uint32_t kCounterWords = kMaxV + 2;

  static constexpr uint32_t kFc1Items = kInter / 64;    // per v: 64 channels (128 interleaved up/gate rows)
  static constexpr uint32_t kFc2Items = kHidden / 256;  // per v: two 128-row W2 tiles
  static constexpr uint32_t kFc1Stages = kHidden / 256;
  static constexpr uint32_t kFc2Stages = kInter / 128;
  static constexpr uint32_t kFc1KBlocks = kHidden / 128;

  static_assert(kHidden % 256 == 0 && kInter % 128 == 0);
  static_assert(kBlockN == 16 || kBlockN == 32, "MMA N % 16 at M 128");
  static_assert(kNumExperts % 4 == 0 && kNumExperts <= kRouteThreads && kMaxRows <= 4 * kRouteThreads);
  static_assert(kNumExperts < 1024 && kMaxTotalRows <= 4096 && kMaxM / kBlockN <= 16, "VInfo fields");
  static_assert(kMaxV < (1u << 16));

  static constexpr uint64_t align_up(uint64_t x) {
    return (x + 255) / 256 * 256;
  }
  static constexpr uint64_t kCountersOffset = 0;
  static constexpr uint64_t kVInfoOffset = align_up(kCountersOffset + kCounterWords * 4);
  static constexpr uint64_t kTokenBitsOffset = align_up(kVInfoOffset + (kMaxV + 1) * 4);
  static constexpr uint64_t kActOffset = align_up(kTokenBitsOffset + uint64_t(kMaxV) * kMaxWords * 4);
  static constexpr uint32_t kActSfAtoms = kInter / 128;
  static constexpr uint64_t kActSfOffset = align_up(kActOffset + uint64_t(kMaxTotalRows + kBlockN) * kInter);
  static constexpr uint64_t kX8Offset = align_up(kActSfOffset + uint64_t(kMaxV) * kActSfAtoms * 512);
  static constexpr uint64_t kXSfOffset = align_up(kX8Offset + uint64_t(kMaxM) * kHidden);
  static constexpr uint64_t kWorkspaceBytes = align_up(kXSfOffset + uint64_t(kMaxM) * (kHidden / 32));
};

// lanes 4 j .. 4 j + 3 hold the 32-element block j of a bf16 row, one 16-byte vector (8 elements, vector i) each: the
// block's e4m3 bytes under its UE8M0 scale into x8[8 i, 8 i + 8), the scale byte into sf[i / 4]
// FlashInfer's BF16 input quantizer ignores NaNs when a finite group value exists,
// clamps before converting to E4M3, and treats the smallest UE8M0 bin specially.
SGL_DEVICE uint32_t flashinfer_mx_input_scale(const AlignedVector<uint32_t, 4>& v) {
  uint32_t pair = v[0] & 0x7fff7fffu;
#pragma unroll
  for (uint32_t j = 1; j < 4; ++j) {
    asm("max.bf16x2 %0, %1, %2;" : "=r"(pair) : "r"(pair), "r"(v[j] & 0x7fff7fffu));
  }
  float amax = fmaxf(__uint_as_float(pair << 16), __uint_as_float(pair & 0xffff0000u));
  amax = fmaxf(amax, __shfl_xor_sync(warp::kFullMask, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(warp::kFullMask, amax, 2));
  const uint32_t bits = __float_as_uint(__fmul_rn(amax, 1.0f / 448.0f));
  const uint32_t exp = (bits >> 23) & 0xffu, mant = bits & 0x7fffffu;
  return min(254u, exp + (mant != 0 && (exp != 0 || mant > 0x400000u)));
}

template <bool kFlashInferInput = false>
SGL_DEVICE void quant_mx8(const AlignedVector<uint32_t, 4>& v, uint32_t i, uint8_t* x8, uint8_t* sf) {
  uint32_t sb;
  if constexpr (kFlashInferInput) {
    sb = flashinfer_mx_input_scale(v);
  } else {
    uint32_t m = 0;
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      m = max(m, max(v[j] & 0x7FFFu, (v[j] >> 16) & 0x7FFFu));
    }
    m = max(m, __shfl_xor_sync(warp::kFullMask, m, 1));
    m = max(m, __shfl_xor_sync(warp::kFullMask, m, 2));
    sb = mxfp4_moe::ue8m0_round_up(__uint_as_float(m << 16));
  }
  const float inv = kFlashInferInput && sb == 0 ? 0.0f : __uint_as_float((254u - sb) << 23);
  uint32_t w[4];
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    float lo = __uint_as_float(v[j] << 16) * inv;
    float hi = __uint_as_float(v[j] & 0xffff0000u) * inv;
    if constexpr (kFlashInferInput) {
      lo = fmaxf(-448.0f, fminf(448.0f, lo));
      hi = fmaxf(-448.0f, fminf(448.0f, hi));
    }
    w[j] = __nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3);
  }
  *reinterpret_cast<uint2*>(x8 + 8 * i) = make_uint2(w[0] | (w[1] << 16), w[2] | (w[3] << 16));
  if (i % 4 == 0) sf[i / 4] = static_cast<uint8_t>(sb);
}

// Routing in CTAs 0 and 1; CTA 2 + t quantizes token t into 1x32 MXFP8.
template <class S, bool kPacked, uint32_t kWords, bool kFlashInferInput = false>
__global__ void __launch_bounds__(kRouteThreads, 1) route_amax_kernel(
    const RouteParams p, const uint32_t* __restrict__ x, uint8_t* __restrict__ x8, uint8_t* __restrict__ x_sf) {
  static_assert(S::kHidden % 256 == 0 && S::kHidden / 8 <= kRouteThreads, "one 16-byte vector per thread, whole warps");
  if (blockIdx.x < 2) {
    route<S, kPacked, kWords>(p);
    return;
  }
  PDLTriggerSecondary<true>();
  PDLWaitPrimary<true>();
  const uint32_t tid = threadIdx.x, t = blockIdx.x - 2;
  if (tid < S::kHidden / 8) {
    AlignedVector<uint32_t, 4> v;
    v.load(x + size_t(t) * (S::kHidden / 2), tid);
    quant_mx8<kFlashInferInput>(v, tid, x8 + size_t(t) * S::kHidden, x_sf + size_t(t) * (S::kHidden / 32));
  }
}

struct FusedRouterParams {
  const void* __restrict__ scores;   // [T, kNumExperts] bf16 or fp32
  const float* __restrict__ bias;    // [kNumExperts] fp32
  float* __restrict__ topk_weights;  // [T, kTopK] fp32
  int64_t score_stride;
  float routed_scaling_factor;
  bool renormalize;
  bool apply_scale;
};

inline constexpr uint32_t kRouteStaticSmemLimit = 48 * 1024;

template <class S, uint32_t kWords>
inline constexpr uint32_t kFusedRouterSmemBytes = S::kNumExperts * kWords * 6 + kMaxM * S::kTopK * 4 + 32 * 4;

// Single-group biased sigmoid top-k (AOT-gate numerics, bit-exact with
// _router_triton_kernel) fused into CTA 0 of route_amax_kernel, keeping the
// selected expert ids in shared memory for the permutation scan.
template <class S, typename TScore, uint32_t kWords>
SGL_DEVICE void route_fused_sigmoid(const RouteParams& p, const FusedRouterParams& rp) {
  constexpr uint32_t kNumExperts = S::kNumExperts, kTopK = S::kTopK, kBlockN = S::kBlockN;
  static_assert(kWords <= kMaxWords && (kWords & (kWords - 1)) == 0);
  static_assert(kNumExperts % 32 == 0 && kTopK <= 32, "warp sigmoid_bias_topk requires E % 32 == 0 and topk <= 32");
  static_assert(kNumExperts * kWords * 6 + kMaxM * kTopK * 4 + 32 * 4 <= 48 * 1024, "static smem");
  __shared__ alignas(16) uint32_t s_bits[kWords][kNumExperts];
  __shared__ uint16_t s_row[kWords][kNumExperts];
  __shared__ alignas(16) int32_t s_ids[kMaxM * kTopK];
  __shared__ uint32_t s_scan[32];
  const uint32_t tid = threadIdx.x;
  if (blockIdx.x == 1) {
    PDLWaitPrimary<true>();
    for (uint32_t i = tid; i < S::kCounterWords; i += kRouteThreads) {
      p.counters[i] = 0;
    }
    return;
  }
  PDLTriggerSecondary<true>();
  const uint32_t lane_id = tid % 32, warp_id = tid / 32;
  AlignedVector<uint32_t, 4> zero;
  zero.fill(0);
  for (uint32_t i = tid; i < kWords * kNumExperts / 4; i += kRouteThreads) {
    zero.store(s_bits, i);
  }
  PDLWaitPrimary<true>();

  constexpr uint32_t kNumWarps = kRouteThreads / 32;
  for (uint32_t tok = warp_id; tok < p.num_tokens; tok += kNumWarps) {
    const auto* row = static_cast<const TScore*>(rp.scores) + static_cast<int64_t>(tok) * rp.score_stride;
    float my_w, sum;
    int32_t my_i;
    moe::radix::sigmoid_bias_topk<kNumExperts, kTopK>(row, rp.bias, lane_id, my_w, my_i, sum);
    if (lane_id < kTopK) {
      if (rp.renormalize) my_w = __fmul_rn(my_w, __frcp_rn(sum > 0.0f ? sum : 1.0f));
      if (rp.apply_scale) my_w = __fmul_rn(my_w, rp.routed_scaling_factor);
      rp.topk_weights[static_cast<int64_t>(tok) * kTopK + lane_id] = my_w;
      s_ids[tok * kTopK + lane_id] = my_i;
    }
  }
  __syncthreads();

  const uint32_t num_ids = p.num_tokens * kTopK;
  uint32_t t[4];
  bool in[4];
  AlignedVector<uint32_t, 4> ids;
  ids.fill(0);
  if constexpr (kTopK % 4 == 0) {
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      t[j] = tid / (kTopK / 4);
      in[j] = t[j] < p.num_tokens;
    }
    if (in[0]) ids.load(reinterpret_cast<const uint32_t*>(s_ids), tid);
  } else {
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      t[j] = (4 * tid + j) / kTopK;
      in[j] = 4 * tid + j < num_ids;
    }
    if (in[3]) {
      ids.load(reinterpret_cast<const uint32_t*>(s_ids), tid);
    } else {
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        if (in[j]) ids[j] = static_cast<uint32_t>(s_ids[4 * tid + j]);
      }
    }
  }
  bool valid[4];
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    ids[j] -= p.expert_offset;
    valid[j] = in[j] && ids[j] < kNumExperts;
  }
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    uint32_t* const word = valid[j] ? &s_bits[t[j] / 32][ids[j]] : &s_bits[0][lane_id];
    atomicOr(word, valid[j] ? 1u << (t[j] % 32) : 0u);
  }
  __syncthreads();
  const uint32_t e = tid;
  AlignedVector<uint32_t, kMaxWords> bits;
  bits.fill(0);
  uint32_t cnt = 0;
#pragma unroll
  for (uint32_t w = 0; w < kWords; ++w) {
    bits[w] = e < kNumExperts ? s_bits[w][e] : 0u;
    cnt += __popc(bits[w]);
  }
  const uint32_t nv = div_ceil(cnt, kBlockN);
  const uint32_t packed = nv | (cnt << 16);
  const uint32_t incl = warp::inclusive_sum(packed, lane_id);
  if (lane_id == 31) s_scan[warp_id] = incl;
  __syncthreads();
  const uint32_t excl = warp::reduce_sum(lane_id < warp_id ? s_scan[lane_id] : 0u) + incl - packed;
  const uint32_t v0 = excl & 0xFFFF, r0 = excl >> 16;
  if (e < kNumExperts) {
    uint32_t r = r0;
#pragma unroll
    for (uint32_t w = 0; w < kWords; ++w) {
      s_row[w][e] = static_cast<uint16_t>(r);
      r += __popc(bits[w]);
    }
  }
  __syncthreads();
  if (e < kNumExperts) {
    for (uint32_t c = 0; c < nv; ++c) {
      p.vinfo[v0 + c] = VInfo::pack(e, r0 + c * kBlockN, min(kBlockN, cnt - c * kBlockN), c);
      bits.store(p.token_bits, v0 + c);
    }
  }
  if (e == kNumExperts - 1) p.vinfo[S::kMaxV] = v0 + nv;
  AlignedVector<uint32_t, 4> rows;
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    const uint32_t w = valid[j] ? t[j] / 32 : 0u, id = valid[j] ? ids[j] : 0u;
    const uint32_t below = s_bits[w][id] & ((1u << (t[j] % 32)) - 1);
    rows[j] = valid[j] ? s_row[w][id] + __popc(below) : ~0u;
  }
  if (in[3]) {
    rows.store(p.expanded_idx, tid);
  } else if constexpr (kTopK % 4 != 0) {
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      if (in[j]) p.expanded_idx[4 * tid + j] = static_cast<int32_t>(rows[j]);
    }
  }
}

// Shared-expert routing helper: prepends `nv_sh` virtual experts for the shared
// expert (e = kNumExperts, rows [0, num_tokens)) when kHasFusedShared, shifts
// routed virtual experts & rows accordingly, and zeroes counters.
template <
    class S,
    typename TScore,
    uint32_t kWords,
    uint32_t kBlockThreads,
    bool kFusedRouter,
    bool kPacked,
    bool kHasFusedShared>
SGL_DEVICE void route_fused_shared_impl(const RouteParams& p, const FusedRouterParams& rp) {
  constexpr uint32_t kNumExperts = S::kNumExperts, kTopK = S::kTopK, kBlockN = S::kBlockN;
  static_assert(kWords <= kMaxWords && (kWords & (kWords - 1)) == 0);
  static_assert(kBlockThreads >= kNumExperts && kBlockThreads % 32 == 0);
  __shared__ alignas(16) uint32_t s_bits[kWords][kNumExperts];
  __shared__ uint16_t s_row[kWords][kNumExperts];
  __shared__ alignas(16) int32_t s_ids[kFusedRouter ? kMaxM * kTopK : 1];
  __shared__ uint32_t s_scan[kBlockThreads / 32];
  const uint32_t tid = threadIdx.x;
  if (blockIdx.x == 1) {
    PDLWaitPrimary<true>();
    constexpr uint32_t kZeroWords = S::kCounterWords;
    if constexpr (kZeroWords % 4 == 0) {
      AlignedVector<uint32_t, 4> z;
      z.fill(0);
      for (uint32_t i = tid; i < kZeroWords / 4; i += kBlockThreads) {
        z.store(p.counters, i);
      }
    } else {
      for (uint32_t i = tid; i < kZeroWords; i += kBlockThreads) {
        p.counters[i] = 0;
      }
    }
    return;
  }
  PDLTriggerSecondary<true>();
  const uint32_t lane_id = tid % 32, warp_id = tid / 32;
  AlignedVector<uint32_t, 4> zero;
  zero.fill(0);
  for (uint32_t i = tid; i < kWords * kNumExperts / 4; i += kBlockThreads) {
    zero.store(s_bits, i);
  }
  PDLWaitPrimary<true>();

  if constexpr (kFusedRouter) {
    constexpr uint32_t kNumWarps = kBlockThreads / 32;
    for (uint32_t tok = warp_id; tok < p.num_tokens; tok += kNumWarps) {
      const auto* row = static_cast<const TScore*>(rp.scores) + static_cast<int64_t>(tok) * rp.score_stride;
      float my_w, sum;
      int32_t my_i;
      moe::radix::sigmoid_bias_topk<kNumExperts, kTopK>(row, rp.bias, lane_id, my_w, my_i, sum);
      if (lane_id < kTopK) {
        if (rp.renormalize) my_w = __fmul_rn(my_w, __frcp_rn(sum > 0.0f ? sum : 1.0f));
        if (rp.apply_scale) my_w = __fmul_rn(my_w, rp.routed_scaling_factor);
        rp.topk_weights[static_cast<int64_t>(tok) * kTopK + lane_id] = my_w;
        s_ids[tok * kTopK + lane_id] = my_i;
      }
    }
  }
  __syncthreads();

  const uint32_t num_ids = p.num_tokens * kTopK;
  const int32_t* id_src = kFusedRouter ? s_ids : p.topk_ids;
  uint32_t t[4];
  bool in[4];
  AlignedVector<uint32_t, 4> ids;
  ids.fill(0);
  if constexpr (kTopK % 4 == 0) {
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      t[j] = tid / (kTopK / 4);
      in[j] = t[j] < p.num_tokens;
    }
    if (in[0]) ids.load(reinterpret_cast<const uint32_t*>(id_src), tid);
  } else {
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      t[j] = (4 * tid + j) / kTopK;
      in[j] = 4 * tid + j < num_ids;
    }
    if (in[3]) {
      ids.load(reinterpret_cast<const uint32_t*>(id_src), tid);
    } else {
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        if (in[j]) ids[j] = static_cast<uint32_t>(id_src[4 * tid + j]);
      }
    }
  }
  if constexpr (!kFusedRouter && kPacked) {
    AlignedVector<uint16_t, 4> wts;
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      wts[j] = static_cast<uint16_t>(ids[j] & 0xFFFFu);
      ids[j] = static_cast<uint32_t>(static_cast<int32_t>(ids[j]) >> 16);
    }
    if (in[3]) {
      wts.store(p.topk_weights, tid);
    } else if constexpr (kTopK % 4 != 0) {
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        if (in[j]) p.topk_weights[4 * tid + j] = wts[j];
      }
    }
  }
  bool valid[4];
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    ids[j] -= p.expert_offset;
    valid[j] = in[j] && ids[j] < kNumExperts;
  }
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    uint32_t* const word = valid[j] ? &s_bits[t[j] / 32][ids[j]] : &s_bits[0][lane_id];
    atomicOr(word, valid[j] ? 1u << (t[j] % 32) : 0u);
  }
  __syncthreads();

  const uint32_t nv_sh = kHasFusedShared ? div_ceil(p.num_tokens, kBlockN) : 0u;
  const uint32_t r_sh = kHasFusedShared ? p.num_tokens : 0u;

  const uint32_t e = tid;
  AlignedVector<uint32_t, kMaxWords> bits;
  bits.fill(0);
  uint32_t cnt = 0;
#pragma unroll
  for (uint32_t w = 0; w < kWords; ++w) {
    bits[w] = e < kNumExperts ? s_bits[w][e] : 0u;
    cnt += __popc(bits[w]);
  }
  const uint32_t nv = div_ceil(cnt, kBlockN);
  const uint32_t packed = nv | (cnt << 16);
  const uint32_t incl = warp::inclusive_sum(packed, lane_id);
  if (lane_id == 31) s_scan[warp_id] = incl;
  __syncthreads();
  const uint32_t excl = warp::reduce_sum(lane_id < warp_id ? s_scan[lane_id] : 0u) + incl - packed;
  const uint32_t v0 = nv_sh + (excl & 0xFFFF), r0 = r_sh + (excl >> 16);
  if (e < kNumExperts) {
    uint32_t r = r0;
#pragma unroll
    for (uint32_t w = 0; w < kWords; ++w) {
      s_row[w][e] = static_cast<uint16_t>(r);
      r += __popc(bits[w]);
    }
  }
  if constexpr (kHasFusedShared) {
    if (e < nv_sh) {
      AlignedVector<uint32_t, kMaxWords> sh_bits;
#pragma unroll
      for (uint32_t w = 0; w < kMaxWords; ++w) {
        const uint32_t rem = p.num_tokens > 32 * w ? p.num_tokens - 32 * w : 0u;
        sh_bits[w] = rem >= 32 ? ~0u : (1u << rem) - 1u;
      }
      p.vinfo[e] = VInfo::pack(kNumExperts, e * kBlockN, min(kBlockN, p.num_tokens - e * kBlockN), e);
      sh_bits.store(p.token_bits, e);
    }
  }
  __syncthreads();
  if (e < kNumExperts) {
    for (uint32_t c = 0; c < nv; ++c) {
      p.vinfo[v0 + c] = VInfo::pack(e, r0 + c * kBlockN, min(kBlockN, cnt - c * kBlockN), c);
      bits.store(p.token_bits, v0 + c);
    }
  }
  if (e == kNumExperts - 1) p.vinfo[S::kMaxV] = v0 + nv;
  AlignedVector<uint32_t, 4> rows;
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    const uint32_t w = valid[j] ? t[j] / 32 : 0u, id = valid[j] ? ids[j] : 0u;
    const uint32_t below = s_bits[w][id] & ((1u << (t[j] % 32)) - 1);
    rows[j] = valid[j] ? s_row[w][id] + __popc(below) : ~0u;
  }
  if (in[3]) {
    rows.store(p.expanded_idx, tid);
  } else if constexpr (kTopK % 4 != 0) {
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      if (in[j]) p.expanded_idx[4 * tid + j] = static_cast<int32_t>(rows[j]);
    }
  }
}

template <
    class S,
    typename TScore,
    uint32_t kWords,
    uint32_t kBlockThreads,
    bool kFusedRouter,
    bool kPacked,
    bool kHasFusedShared>
__global__ void __launch_bounds__(kBlockThreads, 1) route_fused_shared_amax_kernel(
    const RouteParams p,
    const FusedRouterParams rp,
    const uint32_t* __restrict__ x,
    uint8_t* __restrict__ x8,
    uint8_t* __restrict__ x_sf) {
  static_assert(S::kHidden % 256 == 0, "whole warps of 16-byte vectors");
  if (blockIdx.x < 2) {
    route_fused_shared_impl<S, TScore, kWords, kBlockThreads, kFusedRouter, kPacked, kHasFusedShared>(p, rp);
    return;
  }
  PDLTriggerSecondary<true>();
  PDLWaitPrimary<true>();
  const uint32_t tid = threadIdx.x, t = blockIdx.x - 2;
  for (uint32_t i = tid; i < S::kHidden / 8; i += kBlockThreads) {
    AlignedVector<uint32_t, 4> v;
    v.load(x + size_t(t) * (S::kHidden / 2), i);
    quant_mx8(v, i, x8 + size_t(t) * S::kHidden, x_sf + size_t(t) * (S::kHidden / 32));
  }
}

// Fast packed64 route + quant_mx8 kernel for M <= 32 (kWords = 1, kHasFusedShared = true):
// reads precomputed (radix_key << 32 | act_bits)
// produced by tiny_mma_sigmoid_bias_packed_kernel, zeroes p.counters in CTA 0
// after PDLWaitPrimary (preserving PDL memory ordering when sharing a workspace
// across back-to-back MoE calls while eliminating CTA 1), and keeps selected
// expert ids in registers (eliminating s_ids smem roundtrip).
template <class S, uint32_t kBlockThreads>
__global__ void __launch_bounds__(kBlockThreads, 1) route_packed_shared_amax_kernel(
    const RouteParams p,
    const uint64_t* __restrict__ pre_ka,
    const int64_t ka_stride,
    float* __restrict__ topk_weights,
    const uint32_t* __restrict__ x,
    uint8_t* __restrict__ x8,
    uint8_t* __restrict__ x_sf,
    const float routed_scaling_factor,
    const bool renormalize,
    const bool apply_scale) {
  constexpr uint32_t kNumExperts = S::kNumExperts;
  constexpr uint32_t kTopK = S::kTopK;
  constexpr uint32_t kBlockN = S::kBlockN;
  constexpr uint32_t kNumWarps = kBlockThreads / 32;
  constexpr uint32_t kPerLane = kNumExperts / 32;
  static_assert(S::kHidden % 256 == 0, "whole warps of 16-byte vectors");
  static_assert(kBlockThreads >= kNumExperts && kBlockThreads % 32 == 0);
  static_assert(kNumExperts % 32 == 0 && kTopK <= 32);
  const uint32_t tid = threadIdx.x;

  if (blockIdx.x >= 1) {
    PDLTriggerSecondary<true>();
    PDLWaitPrimary<true>();
    const uint32_t t = blockIdx.x - 1;
    for (uint32_t i = tid; i < S::kHidden / 8; i += kBlockThreads) {
      AlignedVector<uint32_t, 4> v;
      v.load(x + size_t(t) * (S::kHidden / 2), i);
      quant_mx8(v, i, x8 + size_t(t) * S::kHidden, x_sf + size_t(t) * (S::kHidden / 32));
    }
    return;
  }

  PDLTriggerSecondary<true>();
  __shared__ alignas(16) uint32_t s_bits[kNumExperts];
  __shared__ uint16_t s_row[kNumExperts];
  __shared__ uint32_t s_scan[kNumWarps];

  if (tid < kNumExperts) s_bits[tid] = 0u;
  PDLWaitPrimary<true>();
  {
    constexpr uint32_t kZeroWords = S::kCounterWords;
    if constexpr (kZeroWords % 4 == 0) {
      AlignedVector<uint32_t, 4> z;
      z.fill(0);
      for (uint32_t i = tid; i < kZeroWords / 4; i += kBlockThreads) {
        z.store(p.counters, i);
      }
    } else {
      for (uint32_t i = tid; i < kZeroWords; i += kBlockThreads) {
        p.counters[i] = 0u;
      }
    }
  }
  __syncthreads();

  const uint32_t lane_id = tid % 32;
  const uint32_t warp_id = tid / 32;
  // Supports up to 32 tokens with kBlockThreads >= 256 (<= 4 tokens per warp).
  constexpr uint32_t kMaxTokPerWarp = (32 + kNumWarps - 1) / kNumWarps;
  int32_t reg_ids[kMaxTokPerWarp];
  uint32_t n_mine = 0;
  for (uint32_t tok = warp_id; tok < p.num_tokens; tok += kNumWarps, ++n_mine) {
    const uint64_t* karow = pre_ka + static_cast<int64_t>(tok) * ka_stride;
    uint32_t key[kPerLane];
    float act[kPerLane];
#pragma unroll
    for (uint32_t j = 0; j < kPerLane; ++j) {
      const uint64_t pk = karow[j * 32 + lane_id];
      act[j] = __uint_as_float(static_cast<uint32_t>(pk));
      key[j] = static_cast<uint32_t>(pk >> 32);
    }
    float my_w = 0.0f;
    float sum = 0.0f;
    int32_t my_i = 0;
#pragma unroll
    for (uint32_t k = 0; k < kTopK; ++k) {
      uint32_t m = key[0];
#pragma unroll
      for (uint32_t j = 1; j < kPerLane; ++j) {
        m = max(m, key[j]);
      }
      uint32_t gm;
      asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(gm) : "r"(m));
      uint32_t cand = 0xffffffffu;
#pragma unroll
      for (int j = static_cast<int>(kPerLane) - 1; j >= 0; --j) {
        if (key[j] == gm) cand = static_cast<uint32_t>(j) * 32u + lane_id;
      }
      uint32_t be;
      asm volatile("redux.sync.min.u32 %0, %1, 0xffffffff;" : "=r"(be) : "r"(cand));
      const uint32_t owner = be % 32u;
      const uint32_t slot = be / 32u;
      float wa = 0.0f;
      if (lane_id == owner) {
#pragma unroll
        for (uint32_t j = 0; j < kPerLane; ++j) {
          if (j == slot) {
            wa = act[j];
            key[j] = 0u;
          }
        }
      }
      wa = __shfl_sync(0xffffffffu, wa, owner);
      sum = __fadd_rn(sum, wa);
      if (lane_id == k) {
        my_w = wa;
        my_i = static_cast<int32_t>(be);
      }
    }
    if (lane_id < kTopK) {
      if (renormalize) my_w = __fmul_rn(my_w, __frcp_rn(sum > 0.0f ? sum : 1.0f));
      if (apply_scale) my_w = __fmul_rn(my_w, routed_scaling_factor);
      topk_weights[static_cast<int64_t>(tok) * kTopK + lane_id] = my_w;
      reg_ids[n_mine] = my_i;
      atomicOr(&s_bits[my_i], 1u << tok);
    }
  }
  __syncthreads();

  const uint32_t nv_sh = div_ceil(p.num_tokens, kBlockN);
  const uint32_t r_sh = p.num_tokens;
  const uint32_t e = tid;
  const uint32_t b = e < kNumExperts ? s_bits[e] : 0u;
  const uint32_t cnt = __popc(b);
  const uint32_t nv = div_ceil(cnt, kBlockN);
  const uint32_t packed = nv | (cnt << 16);
  const uint32_t incl = warp::inclusive_sum(packed, lane_id);
  if (lane_id == 31) s_scan[warp_id] = incl;
  __syncthreads();
  const uint32_t excl = warp::reduce_sum(lane_id < warp_id ? s_scan[lane_id] : 0u) + incl - packed;
  const uint32_t v0 = nv_sh + (excl & 0xFFFFu);
  const uint32_t r0 = r_sh + (excl >> 16);
  if (e < kNumExperts) s_row[e] = static_cast<uint16_t>(r0);

  if (e < nv_sh) {
    AlignedVector<uint32_t, kMaxWords> sh_bits;
#pragma unroll
    for (uint32_t w = 0; w < kMaxWords; ++w) {
      const uint32_t rem = p.num_tokens > 32 * w ? p.num_tokens - 32 * w : 0u;
      sh_bits[w] = rem >= 32 ? ~0u : (1u << rem) - 1u;
    }
    p.vinfo[e] = VInfo::pack(kNumExperts, e * kBlockN, min(kBlockN, p.num_tokens - e * kBlockN), e);
    sh_bits.store(p.token_bits, e);
  }
  __syncthreads();

  if (e < kNumExperts && nv > 0) {
    AlignedVector<uint32_t, kMaxWords> bits;
    bits.fill(0);
    bits[0] = b;
    for (uint32_t c = 0; c < nv; ++c) {
      p.vinfo[v0 + c] = VInfo::pack(e, r0 + c * kBlockN, min(kBlockN, cnt - c * kBlockN), c);
      bits.store(p.token_bits, v0 + c);
    }
  }
  if (e == kNumExperts - 1) p.vinfo[S::kMaxV] = v0 + nv;

  if (lane_id < kTopK) {
    uint32_t idx_i = 0;
    for (uint32_t tok = warp_id; tok < p.num_tokens; tok += kNumWarps, ++idx_i) {
      const int32_t id = reg_ids[idx_i];
      const uint32_t below = s_bits[id] & ((1u << tok) - 1u);
      p.expanded_idx[static_cast<int64_t>(tok) * kTopK + lane_id] = static_cast<int32_t>(s_row[id] + __popc(below));
    }
  }
}

template <class S, typename TScore, uint32_t kWords>
__global__ void __launch_bounds__(kRouteThreads, 1) route_fused_sigmoid_amax_kernel(
    const RouteParams p,
    const FusedRouterParams rp,
    const uint32_t* __restrict__ x,
    uint8_t* __restrict__ x8,
    uint8_t* __restrict__ x_sf) {
  static_assert(S::kHidden % 256 == 0 && S::kHidden / 8 <= kRouteThreads, "one 16-byte vector per thread, whole warps");
  if (blockIdx.x < 2) {
    route_fused_sigmoid<S, TScore, kWords>(p, rp);
    return;
  }
  PDLTriggerSecondary<true>();
  PDLWaitPrimary<true>();
  const uint32_t tid = threadIdx.x, t = blockIdx.x - 2;
  if (tid < S::kHidden / 8) {
    AlignedVector<uint32_t, 4> v;
    v.load(x + size_t(t) * (S::kHidden / 2), tid);
    quant_mx8(v, tid, x8 + size_t(t) * S::kHidden, x_sf + size_t(t) * (S::kHidden / 32));
  }
}

struct Params {
  const uint32_t* __restrict__ token_bits;  // [kMaxV, kMaxWords]
  const uint32_t* __restrict__ vinfo;       // [kMaxV + 1]
  uint8_t* __restrict__ act;                // [kMaxTotalRows, I] e4m3 permuted rows
  bf16_t* __restrict__ gemm2_out;           // [>= T * top-k, H] permuted rows
  uint32_t* __restrict__ counters;          // [kCounterWords]
  const uint8_t* __restrict__ x_sf;         // [T, H / 32] UE8M0 scales of the e4m3 rows tmap_x reads
  uint8_t* __restrict__ act_sf;             // [kMaxV * I / 128, 512] 128x4 atoms per virtual expert
  const uint8_t* __restrict__ w13_sf;       // [E, 2 I / 128, H / 128, 512] atoms
  const uint8_t* __restrict__ w2_sf;        // [E, H / 128, I / 128, 512] atoms
  const uint8_t* __restrict__ sh_w13_sf = nullptr;
  const uint8_t* __restrict__ sh_w2_sf = nullptr;
};

template <uint32_t kBlockN, uint32_t kStages, uint32_t kFc1KBlocks>
struct Smem {
  // per stage: two weight boxes (FC1: K 128 each of one 64-channel item's 128 rows; FC2: the two M tiles),
  // their token boxes (FC2 uses the first for both) and four scale atoms (weight boxes', token boxes')
  static constexpr uint32_t kABoxBytes = 128 * 128;
  static constexpr uint32_t kBBoxBytes = kBlockN * 128;
  static constexpr uint32_t kSlotBytes = 2 * kABoxBytes + 2 * kBBoxBytes + 4 * kAtomBytes;
  static_assert(kSlotBytes % 1024 == 0 && kBBoxBytes % 1024 == 0);
  struct Info {
    uint16_t tok[kBlockN];  // FC1: token of each column
    uint32_t v, tile, e, row_base;
    uint32_t n_fc1, n_fc2;  // tokens of an FC1 / FC2 item, 0 in the other field; both 0: no more work
  };

  uint8_t slots[kStages][kSlotBytes];
  Info info[kInfoDepth];
  uint32_t xsf[kBlockN][kFc1KBlocks];  // FC1: per token column, its 4 scale bytes of each K 128
  uint32_t xch[4][kBlockN];            // FC1 epilogue: per warp, per token, the |activation| max
  uint64_t full[kStages], empty[kStages];
  uint64_t tmem_full[2], tmem_empty[2];
  uint64_t info_full[kInfoDepth], info_empty[kInfoDepth];
  uint32_t tmem_base;

  SGL_DEVICE uint8_t* a(uint32_t s, uint32_t box) {
    return slots[s] + box * kABoxBytes;
  }
  SGL_DEVICE uint8_t* b(uint32_t s, uint32_t box) {
    return slots[s] + 2 * kABoxBytes + box * kBBoxBytes;
  }
  SGL_DEVICE uint8_t* sfa(uint32_t s, uint32_t box) {
    return slots[s] + 2 * kABoxBytes + 2 * kBBoxBytes + box * kAtomBytes;
  }
  SGL_DEVICE uint8_t* sfb(uint32_t s, uint32_t box) {
    return sfa(s, 2 + box);
  }
};

template <uint32_t kBlockN, uint32_t kFc1KBlocks, uint32_t kBudget>
constexpr uint32_t num_stages() {
  using S1 = Smem<kBlockN, 1, kFc1KBlocks>;
  constexpr uint32_t kPerStage = S1::kSlotBytes + 2 * sizeof(uint64_t);
  constexpr uint32_t kStages = (kBudget - 1024 - (sizeof(S1) - kPerStage)) / kPerStage;
  static_assert(sizeof(Smem<kBlockN, kStages, kFc1KBlocks>) + 1024 <= kBudget);
  return kStages;
}

// warp 3 also allocates TMEM; the epilogue warps sit at 4..7 so that warp % 4 is their TMEM lane quarter
enum Role { WARP_TMA = 0, WARP_MMA = 1, WARP_SCHED = 2, WARP_FOLD = 3, WARP_EPI_START = 4 };
enum Barrier { BAR_EPI_ALL = 1 };
inline constexpr uint32_t kThreads = 32 * (WARP_EPI_START + 4);

template <
    class Sh,
    uint32_t kFc1Prefetch,
    uint32_t kFc2Prefetch,
    auto kAct,
    uint32_t kBudget,
    bool kHasFusedShared = false,
    bool kFlashInferEpilogue = false>
SGL_DEVICE void moe_kernel_impl(
    const CUtensorMap& tmap_w13,
    const CUtensorMap& tmap_w2,
    const CUtensorMap& tmap_x,
    const CUtensorMap& tmap_act,
    const CUtensorMap* tmap_sh_w13,
    const CUtensorMap* tmap_sh_w2,
    const Params& p) {
  constexpr uint32_t kHidden = Sh::kHidden, kInter = Sh::kInter;
  constexpr uint32_t kBlockN = Sh::kBlockN, kMaxV = Sh::kMaxV;
  constexpr uint32_t kFc1Items = Sh::kFc1Items, kFc2Items = Sh::kFc2Items;
  constexpr uint32_t kFc1Stages = Sh::kFc1Stages, kFc2Stages = Sh::kFc2Stages;
  constexpr uint32_t kStages = num_stages<kBlockN, Sh::kFc1KBlocks, kBudget>();
  static_assert(kStages >= 2);
  using S = Smem<kBlockN, kStages, Sh::kFc1KBlocks>;
  using Desc = device::ptx::TCGen05Common;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  S& smem = *reinterpret_cast<S*>(smem_raw + ((1024u - (ptx::to_shared(smem_raw) & 1023u)) & 1023u));
  const uint32_t warp_id = __shfl_sync(warp::kFullMask, threadIdx.x / 32, 0);
  const uint32_t lane_id = get_lane_id();

  // TMEM: 2 accumulator slots of 2 x kBlockN columns (one half per weight box), then 16 scale columns per stage
  constexpr uint32_t kSfCol = 4 * kBlockN;
  constexpr uint32_t kTmemCols = get_tmem_cols(kSfCol + 16 * kStages);

  if (warp_id == 3) {
    tcgen05::alloc(&smem.tmem_base, kTmemCols);
    tcgen05::fence_before_thread_sync();
  } else if (warp_id == 1 && lane_id == 0) {
    for (uint32_t s = 0; s < kStages; ++s) {
      ptx::mbar_init(&smem.full[s], 2);  // the producer and the scale warp
      ptx::mbar_init(&smem.empty[s], 1);
    }
    for (uint32_t i = 0; i < 2; ++i) {
      ptx::mbar_init(&smem.tmem_full[i], 1);
      ptx::mbar_init(&smem.tmem_empty[i], 4);
    }
    for (uint32_t i = 0; i < kInfoDepth; ++i) {
      ptx::mbar_init(&smem.info_full[i], 1);
      ptx::mbar_init(&smem.info_empty[i], 2);  // MMA once the item's stages have landed; the epilogue
    }
    ptx::fence_barrier_init();
  } else if (warp_id == 0 && lane_id == 0) {
    ptx::prefetch_tensormap(&tmap_w13);
    ptx::prefetch_tensormap(&tmap_w2);
    ptx::prefetch_tensormap(&tmap_x);
    ptx::prefetch_tensormap(&tmap_act);
    if constexpr (kHasFusedShared) {
      ptx::prefetch_tensormap(tmap_sh_w13);
      ptx::prefetch_tensormap(tmap_sh_w2);
    }
  }
  PDLWaitPrimary<true>();
  __syncthreads();
  tcgen05::fence_after_thread_sync();
  const uint32_t tmem_base = smem.tmem_base;
  const uint32_t num_v = p.vinfo[kMaxV];

  if (warp_id == WARP_TMA) {
    const uint64_t policy = ptx::make_evict_first_policy();
    Ring<kStages> ring;
    Ring<kInfoDepth> iring;
    while (true) {
      ptx::mbar_wait_parity(&smem.info_full[iring.stage], iring.phase);
      const auto& inf = smem.info[iring.stage];
      const uint32_t n_tok = inf.n_fc1;
      if (n_tok == 0) break;
      const bool is_sh = kHasFusedShared && (inf.e == Sh::kNumExperts);
      const CUtensorMap* w13_map = is_sh ? tmap_sh_w13 : &tmap_w13;
      const auto y =
          is_sh ? static_cast<int32_t>(inf.tile * 128) : static_cast<int32_t>(inf.e * 2 * kInter + inf.tile * 128);
      const auto y2 = y + 64;
      const uint32_t num_groups = div_ceil(n_tok, 4u);
      const uint32_t g = lane_id / 2, k = lane_id % 2;
      int32_t r[4];
#pragma unroll
      for (uint32_t i = 0; i < 4; ++i) {
        r[i] = inf.tok[min(4 * g + i, n_tok - 1)];
      }
      for (uint32_t st = 0; st < kFc1Stages; ++st) {
        ptx::mbar_wait_parity(&smem.empty[ring.stage], ring.phase ^ 1);
        uint64_t* bar = &smem.full[ring.stage];
        if (lane_id == 0) ptx::mbar_arrive_expect_tx(bar, 2 * kBoxTx + 2 * num_groups * 4 * 128);
        __syncwarp();
        if (g < num_groups) {
          const auto x = static_cast<int32_t>((2 * st + k) * 128);
          ptx::tma_gather4(
              ptx::to_shared(smem.b(ring.stage, k)) + g * 4 * 128, &tmap_x, x, r[0], r[1], r[2], r[3], bar);
        }
        if (lane_id == 0) {
#pragma unroll
          for (uint32_t kk = 0; kk < 2; ++kk) {
            const auto x = static_cast<int32_t>((2 * st + kk) * 128);
            const uint32_t a = ptx::to_shared(smem.a(ring.stage, kk));
            ptx::tma_load_2d_hint(a, w13_map, x, y, bar, policy);
            ptx::tma_load_2d_hint(a + 64 * 128, w13_map, x, y2, bar, policy);
          }
        }
        __syncwarp();
        ring.advance();
      }
      iring.advance();
    }
    while (true) {
      ptx::mbar_wait_parity(&smem.info_full[iring.stage], iring.phase);
      const auto& inf = smem.info[iring.stage];
      if (inf.n_fc2 == 0) break;
      const bool is_sh = kHasFusedShared && (inf.e == Sh::kNumExperts);
      const CUtensorMap* w2_map = is_sh ? tmap_sh_w2 : &tmap_w2;
      const auto y =
          is_sh ? static_cast<int32_t>(2 * inf.tile * 128) : static_cast<int32_t>(inf.e * kHidden + 2 * inf.tile * 128);
      const auto row_base = static_cast<int32_t>(inf.row_base);
      iring.advance();
      for (uint32_t st = 0; st < kFc2Stages; ++st) {
        ptx::mbar_wait_parity(&smem.empty[ring.stage], ring.phase ^ 1);
        if (lane_id == 0) {
          uint64_t* bar = &smem.full[ring.stage];
          ptx::mbar_arrive_expect_tx(bar, 2 * kBoxTx + S::kBBoxBytes);
          const auto x = static_cast<int32_t>(st * 128);
          ptx::tma_load_2d_hint(ptx::to_shared(smem.a(ring.stage, 0)), w2_map, x, y, bar, policy);
          ptx::tma_load_2d_hint(ptx::to_shared(smem.a(ring.stage, 1)), w2_map, x, y + 128, bar, policy);
          ptx::cp_async_bulk_tensor_2d(ptx::to_shared(smem.b(ring.stage, 0)), &tmap_act, x, row_base, bar);
        }
        __syncwarp();
        ring.advance();
      }
    }
  } else if (warp_id == WARP_SCHED) {
    // scheduler: claims items one at a time and publishes them on the info ring (FC1: with the token list)
    static_assert(1 <= kFc1Prefetch && kFc1Prefetch <= kInfoDepth + 1);
    static_assert(2 <= kFc2Prefetch && kFc2Prefetch <= kInfoDepth + 2);
    constexpr bool kFc1Gated = kFc1Prefetch >= 2 && kFc1Prefetch <= kInfoDepth;
    constexpr bool kFc2Gated = kFc2Prefetch <= kInfoDepth + 1;
    Ring<kInfoDepth> iring;
    constexpr uint32_t kHist = std::max({kFc1Prefetch - 1, kFc2Gated ? kFc2Prefetch - 1 : 0u, 1u});
    Ring<kInfoDepth> hist[kHist];
    bool has_hist[kHist] = {};
    const auto remember = [&](const Ring<kInfoDepth>& r) {
#pragma unroll
      for (uint32_t h = kHist - 1; h > 0; --h) {
        hist[h] = hist[h - 1];
        has_hist[h] = has_hist[h - 1];
      }
      hist[0] = r;
      has_hist[0] = true;
    };
    const uint32_t num_items = kFc1Items * num_v;
    {
      uint32_t claim_next = blockIdx.x;
      while (true) {
        const uint32_t i = __shfl_sync(warp::kFullMask, claim_next, 0);
        const uint32_t v = i / kFc1Items;
        const uint32_t tile = i % kFc1Items;
        const VInfo info{p.vinfo[min(v, kMaxV - 1)]};
        AlignedVector<uint32_t, kMaxWords> words;
        words.load(p.token_bits, min(v, kMaxV - 1));
        if (i >= num_items) break;
        const uint32_t n = info.num_tokens(), first = info.chunk() * kBlockN;
        ptx::mbar_wait_parity(&smem.info_empty[iring.stage], iring.phase ^ 1);
        auto& inf = smem.info[iring.stage];
        if (lane_id == 0) {
          inf.v = v;
          inf.tile = tile;
          inf.e = info.expert();
          inf.row_base = info.row_base();
          inf.n_fc1 = n;
          inf.n_fc2 = 0;
        }
        uint32_t seen = 0;
#pragma unroll
        for (uint32_t w = 0; w < kMaxWords; ++w) {
          const uint32_t rank = seen + __popc(words[w] & ((1u << lane_id) - 1)) - first;
          if (((words[w] >> lane_id) & 1) && rank < n) inf.tok[rank] = static_cast<uint16_t>(32 * w + lane_id);
          seen += __popc(words[w]);
        }
        __syncwarp();
        if (lane_id == 0) {
          ptx::mbar_arrive(&smem.info_full[iring.stage]);
          if constexpr (kFc1Prefetch == 1) {
            ptx::mbar_wait_parity(&smem.info_empty[iring.stage], iring.phase);
          } else if constexpr (kFc1Gated) {
            const auto& h = hist[kFc1Prefetch - 2];
            if (has_hist[kFc1Prefetch - 2]) ptx::mbar_wait_parity(&smem.info_empty[h.stage], h.phase);
          }
          claim_next = gridDim.x + atomicAdd(p.counters + Sh::kClaim1Word, 1u);
        }
        remember(iring);
        iring.advance();
      }
    }
    if (warp::elect_one_lane()) {
      uint32_t claim_next = atomicAdd(p.counters + Sh::kClaim2Word, 1u);
      while (true) {
        const uint32_t j = claim_next;
        if (j >= kFc2Items * num_v) break;
        if constexpr (kFc2Gated) {
          const auto& h = hist[kFc2Prefetch - 2];
          if (has_hist[kFc2Prefetch - 2]) ptx::mbar_wait_parity(&smem.info_empty[h.stage], h.phase);
        }
        claim_next = atomicAdd(p.counters + Sh::kClaim2Word, 1u);
        uint32_t v, tile;
        const uint32_t num_full = num_v / 8;
        if (j < num_full * 8 * kFc2Items) {
          const uint32_t r = j % (8 * kFc2Items);
          v = (j / (8 * kFc2Items)) * 8 + r % 8;
          tile = r / 8;
        } else {
          const uint32_t r = j - num_full * 8 * kFc2Items, num_rest = num_v % 8;
          v = num_full * 8 + r % num_rest;
          tile = r / num_rest;
        }
        const VInfo info{p.vinfo[v]};
        while (atomic::ptx::load_acquire_u32(p.counters + v) < kFc1Items)
          ;
        ptx::mbar_wait_parity(&smem.info_empty[iring.stage], iring.phase ^ 1);
        auto& inf = smem.info[iring.stage];
        inf.v = v;
        inf.tile = tile;
        inf.e = info.expert();
        inf.row_base = info.row_base();
        inf.n_fc1 = 0;
        inf.n_fc2 = info.num_tokens();
        ptx::mbar_arrive(&smem.info_full[iring.stage]);
        if constexpr (kFc2Gated) remember(iring);
        iring.advance();
      }
      ptx::mbar_wait_parity(&smem.info_empty[iring.stage], iring.phase ^ 1);
      smem.info[iring.stage].n_fc1 = 0;
      smem.info[iring.stage].n_fc2 = 0;
      ptx::mbar_arrive(&smem.info_full[iring.stage]);
    }
  } else if (warp_id == WARP_FOLD) {
    // scale atoms per stage: the two weight boxes' (bulk copies of the weights' atoms) and the tokens' (row n = token
    // column n); this warp is the second arrival on the full barrier
    Ring<kStages> ring;
    Ring<kInfoDepth> iring;
    while (true) {
      ptx::mbar_wait_parity(&smem.info_full[iring.stage], iring.phase);
      const auto& inf = smem.info[iring.stage];
      const uint32_t n_tok = inf.n_fc1;
      if (n_tok == 0) break;
      constexpr uint32_t kKb = kHidden / 128;
      const bool is_sh_fc1 = kHasFusedShared && (inf.e == Sh::kNumExperts);
      const uint8_t* sfa_src = is_sh_fc1
                                   ? (p.sh_w13_sf + size_t(inf.tile) * kKb * kAtomBytes)
                                   : (p.w13_sf + (size_t(inf.e) * (2 * kInter / 128) + inf.tile) * kKb * kAtomBytes);
      if (lane_id < kBlockN) {
        const auto* src =
            reinterpret_cast<const uint32_t*>(p.x_sf + size_t(inf.tok[min(lane_id, n_tok - 1)]) * (kHidden / 32));
        for (uint32_t kb = 0; kb < kKb; ++kb) {
          smem.xsf[lane_id][kb] = src[kb];
        }
      }
      __syncwarp();
      iring.advance();
      for (uint32_t st = 0; st < kFc1Stages; ++st) {
        ptx::mbar_wait_parity(&smem.empty[ring.stage], ring.phase ^ 1);
#pragma unroll
        for (uint32_t k = 0; k < 2; ++k) {
          AlignedVector<uint32_t, 4> row;
          row.fill(0);
          if (lane_id < kBlockN) row[0] = smem.xsf[lane_id][2 * st + k];
          row.store(smem.sfb(ring.stage, k) + lane_id * 16);
        }
        ptx::fence_proxy_async_shared();
        __syncwarp();
        if (lane_id == 0) {
          uint64_t* bar = &smem.full[ring.stage];
          ptx::mbar_arrive_expect_tx(bar, 2 * kAtomBytes);
#pragma unroll
          for (uint32_t k = 0; k < 2; ++k) {
            ptx::cp_async_bulk_g2s(smem.sfa(ring.stage, k), sfa_src + (2 * st + k) * kAtomBytes, kAtomBytes, bar);
          }
        }
        ring.advance();
      }
    }
    // FC2: the token atom is the virtual expert's intermediate scales (the FC1 epilogues'), one per K 128
    while (true) {
      ptx::mbar_wait_parity(&smem.info_full[iring.stage], iring.phase);
      const auto& inf = smem.info[iring.stage];
      if (inf.n_fc2 == 0) break;
      __syncwarp();
      const uint8_t* sfb_src = p.act_sf + size_t(inf.v) * Sh::kActSfAtoms * kAtomBytes;
      const bool is_sh_fc2 = kHasFusedShared && (inf.e == Sh::kNumExperts);
      const uint8_t* sfa_src =
          is_sh_fc2 ? (p.sh_w2_sf + size_t(2 * inf.tile) * kFc2Stages * kAtomBytes)
                    : (p.w2_sf + (size_t(inf.e) * (kHidden / 128) + 2 * inf.tile) * kFc2Stages * kAtomBytes);
      iring.advance();
      for (uint32_t st = 0; st < kFc2Stages; ++st) {
        ptx::mbar_wait_parity(&smem.empty[ring.stage], ring.phase ^ 1);
        __syncwarp();
        if (lane_id == 0) {
          uint64_t* bar = &smem.full[ring.stage];
          ptx::mbar_arrive_expect_tx(bar, 3 * kAtomBytes);
          ptx::cp_async_bulk_g2s(smem.sfb(ring.stage, 0), sfb_src + st * kAtomBytes, kAtomBytes, bar);
#pragma unroll
          for (uint32_t m = 0; m < 2; ++m) {
            ptx::cp_async_bulk_g2s(
                smem.sfa(ring.stage, m), sfa_src + (m * kFc2Stages + st) * kAtomBytes, kAtomBytes, bar);
          }
        }
        ring.advance();
      }
    }
  } else if (warp_id == WARP_MMA) {
    // MMA issuer: per stage, K 128 of both weight boxes into the two halves of the item's accumulator slot
    Ring<kStages> ring;
    Ring<kInfoDepth> iring;
    Ring<2> acc;
    auto idesc = Desc::make_instr_desc_mxf8<128, 16>();
    const auto run = [&](bool fc1) {
      while (true) {
        ptx::mbar_wait_parity(&smem.info_full[iring.stage], iring.phase);
        const uint32_t n_tok = fc1 ? smem.info[iring.stage].n_fc1 : smem.info[iring.stage].n_fc2;
        if (n_tok == 0) break;
        idesc.n_dim = 2 * div_ceil(n_tok, 16u);
        ptx::mbar_wait_parity(&smem.tmem_empty[acc.stage], acc.phase ^ 1);
        tcgen05::fence_after_thread_sync();
        const uint32_t taddr_d = tmem_base + acc.stage * 2 * kBlockN;
        const uint32_t stages = fc1 ? kFc1Stages : kFc2Stages;
        for (uint32_t st = 0; st < stages; ++st) {
          ptx::mbar_wait_parity(&smem.full[ring.stage], ring.phase);
          tcgen05::fence_after_thread_sync();
          if (warp::elect_one_lane()) {
            // scale columns: weight atoms [0, 8), token atoms [8, 16) (FC2: one)
            const uint32_t sf_col = tmem_base + kSfCol + ring.stage * 16;
#pragma unroll
            for (uint32_t i = 0; i < 2; ++i) {
              tcgen05::cp_32x128b_warpx4(sf_col + 4 * i, Desc::make_desc_sf_chunk(smem.sfa(ring.stage, i)).bits);
              if (fc1 || i == 0) {
                tcgen05::cp_32x128b_warpx4(sf_col + 8 + 4 * i, Desc::make_desc_sf_chunk(smem.sfb(ring.stage, i)).bits);
              }
            }
            // FC1: two K 128 steps into one accumulator; FC2: two M tiles into the two halves, one token box
#pragma unroll
            for (uint32_t box = 0; box < 2; ++box) {
              const auto a0 = Desc::make_desc_kmajor_sw128(smem.a(ring.stage, box));
              const auto b0 = Desc::make_desc_kmajor_sw128(smem.b(ring.stage, fc1 ? box : 0));
#pragma unroll
              for (uint32_t kk = 0; kk < 4; ++kk) {
                tcgen05::mma_mxf8_ss(
                    taddr_d + (fc1 ? 0 : box * kBlockN),
                    a0.advance_bytes(kk * 32).bits,
                    b0.advance_bytes(kk * 32).bits,
                    idesc.with_sf_id(kk).bits,
                    sf_col + box * 4,
                    sf_col + 8 + (fc1 ? box * 4 : 0),
                    (st | kk | (fc1 ? box : 0)) != 0);
              }
            }
            tcgen05::commit(&smem.empty[ring.stage]);
          }
          ring.advance();
        }
        if (lane_id == 0) ptx::mbar_arrive(&smem.info_empty[iring.stage]);
        iring.advance();
        if (warp::elect_one_lane()) tcgen05::commit(&smem.tmem_full[acc.stage]);
        acc.advance();
      }
    };
    run(true);
    run(false);
  } else if (warp_id >= WARP_EPI_START && warp_id < WARP_EPI_START + 4) {
    // epilogue: warp q reads TMEM lanes [32 q, 32 q + 32) = rows 32 q + lane of both weight boxes' tiles
    const uint32_t q = warp_id % 4;
    Ring<2> acc;
    Ring<kInfoDepth> iring;
    float d[2][kBlockN];
    const auto load_scaled = [&](bool fc1) {
      ptx::mbar_wait_parity(&smem.tmem_full[acc.stage], acc.phase);
      tcgen05::fence_after_thread_sync();
      const uint32_t taddr = tmem_base + acc.stage * 2 * kBlockN + ((q * 32) << 16);
      if (fc1) {
        tcgen05::ld_32x32b<kBlockN>(taddr, d[0]);
      } else {
        tcgen05::ld_32x32b<2 * kBlockN>(taddr, d);
      }
      tcgen05::wait_ld();
      tcgen05::fence_before_thread_sync();
      if (lane_id == 0) ptx::mbar_arrive(&smem.tmem_empty[acc.stage]);
      acc.advance();
    };
    // FC1: activation into the intermediate rows, their |activation| max, then publish the item
    while (true) {
      ptx::mbar_wait_parity(&smem.info_full[iring.stage], iring.phase);
      const auto& inf = smem.info[iring.stage];
      const uint32_t v = inf.v, tile = inf.tile, row_base = inf.row_base, n_tok = inf.n_fc1;
      if (n_tok == 0) break;
      ptx::bar_sync(BAR_EPI_ALL, 128);  // all four warps have read the slot
      if (q == 0 && lane_id == 0) ptx::mbar_arrive(&smem.info_empty[iring.stage]);
      iring.advance();
      load_scaled(true);
      // lane l holds tile row 32 q + l = block row i = 4 (l % 8) + l / 8 of block q: channel 16 q + i / 2, W13's
      // first half when i is even (l & 8 == 0), whose second half sits in lane l ^ 8
      const bool first = (lane_id & 8u) == 0;
      const uint32_t ch = 64 * tile + 16 * q + 2 * (lane_id & 7u) + (lane_id >> 4);
#pragma unroll
      for (uint32_t n = 0; n < kBlockN; ++n) {
        const float other = __shfl_xor_sync(warp::kFullMask, d[0][n], 8);
        // kAct(gate, up): [up; gate] rows hold up first
        d[1][n] = first ? kAct(other, d[0][n]) : 0.0f;
        uint32_t magnitude = __float_as_uint(fabsf(d[1][n]));
        if constexpr (kFlashInferEpilogue) {
          // Unsigned max with IEEE fmax NaN semantics and no contribution from the unused half of each pair.
          magnitude = first && magnitude <= 0x7f800000u ? magnitude + 1u : 0u;
        }
        const uint32_t m = warp::reduce_max(magnitude);
        if (lane_id == 0) smem.xch[q][n] = m;
      }
      ptx::bar_sync(BAR_EPI_ALL, 128);
      // warps q and q ^ 1 hold the 32 channels of K-block 2 tile + q / 2: one UE8M0 scale per token
      uint32_t my_sb = 0;
#pragma unroll
      for (uint32_t n = 0; n < kBlockN; ++n) {
        if (n < n_tok) {
          const uint32_t magnitude = max(smem.xch[q][n], smem.xch[q ^ 1u][n]);
          uint32_t sb;
          float inv;
          if constexpr (kFlashInferEpilogue) {
            // TRT-LLM's FC1 epilogue uses a unit scale when fmax.ftz gives zero.
            // Its E8M0-to-BF16 reciprocal also represents 2^-127 when sb == 254.
            const uint32_t bits = magnitude ? magnitude - 1u : 0x7fc00000u;
            const float amax = bits < 0x00800000u ? 448.0f : __uint_as_float(bits);
            sb = __nv_cvt_float_to_e8m0(__fmul_rn(amax, 1.0f / 448.0f), __NV_SATFINITE, cudaRoundPosInf);
            const auto reciprocal = __nv_cvt_e8m0_to_bf16raw(static_cast<uint8_t>(254u - sb));
            inv = __uint_as_float(static_cast<uint32_t>(reciprocal.x) << 16);
          } else {
            sb = mxfp4_moe::ue8m0_round_up(__uint_as_float(magnitude));
            inv = __uint_as_float((254u - sb) << 23);
          }
          if (lane_id == n) my_sb = sb;
          if (first) p.act[size_t(row_base + n) * kInter + ch] = __nv_fp8_e4m3(d[1][n] * inv).__x;
        }
      }
      const uint32_t kb = 2 * tile + q / 2;
      if (q % 2 == 0 && lane_id < n_tok) {
        p.act_sf[(size_t(v) * Sh::kActSfAtoms + kb / 4) * kAtomBytes + lane_id * 16 + kb % 4] =
            static_cast<uint8_t>(my_sb);
      }
      // each thread orders its stores before FC2's async-proxy reads, then one release increment after the barrier
      // (cumulative over the 4 warps' stores)
      ptx::fence_proxy_async_global();
      ptx::bar_sync(BAR_EPI_ALL, 128);
      if (q == 0 && warp::elect_one_lane()) ptx::red_async_release_add(p.counters + v, 1u);
    }
    // FC2: box m holds hidden rows 128 (2 tile + m) + 32 q + row
    while (true) {
      ptx::mbar_wait_parity(&smem.info_full[iring.stage], iring.phase);
      const auto& inf = smem.info[iring.stage];
      const uint32_t tile = inf.tile, row_base = inf.row_base, n_tok = inf.n_fc2;
      ptx::bar_sync(BAR_EPI_ALL, 128);
      if (q == 0 && lane_id == 0) ptx::mbar_arrive(&smem.info_empty[iring.stage]);
      iring.advance();
      if (n_tok == 0) break;
      load_scaled(false);
      const uint32_t num_chunks = div_ceil(n_tok, 8u);
      const uint32_t row = 4 * (lane_id & 7u) + (lane_id >> 3);
#pragma unroll
      for (uint32_t m = 0; m < 2; ++m) {
        const uint32_t o = 128 * (2 * tile + m) + 32 * q + row;
#pragma unroll
        for (uint32_t c = 0; c < kBlockN / 8; ++c) {
          if (c < num_chunks) {
#pragma unroll
            for (uint32_t i = 0; i < 8; ++i) {
              const uint32_t n = c * 8 + i;
              if (n < n_tok) {
                const auto pos = size_t(row_base + n) * kHidden + o;
                if constexpr (kFlashInferEpilogue) {
                  uint32_t packed;
                  asm("cvt.rn.satfinite.bf16x2.f32 %0, %1, %1;" : "=r"(packed) : "f"(d[m][n]));
                  reinterpret_cast<uint16_t*>(p.gemm2_out)[pos] = static_cast<uint16_t>(packed);
                } else {
                  p.gemm2_out[pos] = __float2bfloat16_rn(d[m][n]);
                }
              }
            }
          }
        }
      }
    }
  }

  PDLTriggerSecondary<true>();
  __syncthreads();
  if (warp_id == 3) {
    tcgen05::fence_after_thread_sync();
    tcgen05::dealloc(tmem_base, kTmemCols);
  }
}

template <
    class Sh,
    uint32_t kFc1Prefetch,
    uint32_t kFc2Prefetch,
    auto kAct,
    uint32_t kBudget,
    bool kFlashInferEpilogue = false>
__global__ __launch_bounds__(kThreads, 1) void moe_kernel(
    const __grid_constant__ CUtensorMap tmap_w13,
    const __grid_constant__ CUtensorMap tmap_w2,
    const __grid_constant__ CUtensorMap tmap_x,
    const __grid_constant__ CUtensorMap tmap_act,
    const Params p) {
  moe_kernel_impl<Sh, kFc1Prefetch, kFc2Prefetch, kAct, kBudget, false, kFlashInferEpilogue>(
      tmap_w13, tmap_w2, tmap_x, tmap_act, nullptr, nullptr, p);
}

template <class Sh, uint32_t kFc1Prefetch, uint32_t kFc2Prefetch, auto kAct, uint32_t kBudget>
__global__ __launch_bounds__(kThreads, 1) void moe_fused_shared_kernel(
    const __grid_constant__ CUtensorMap tmap_w13,
    const __grid_constant__ CUtensorMap tmap_w2,
    const __grid_constant__ CUtensorMap tmap_x,
    const __grid_constant__ CUtensorMap tmap_act,
    const __grid_constant__ CUtensorMap tmap_sh_w13,
    const __grid_constant__ CUtensorMap tmap_sh_w2,
    const Params p) {
  moe_kernel_impl<Sh, kFc1Prefetch, kFc2Prefetch, kAct, kBudget, true>(
      tmap_w13, tmap_w2, tmap_x, tmap_act, &tmap_sh_w13, &tmap_sh_w2, p);
}

}  // namespace device::fp8_block_moe

// silu(gate) up; kAct is called as kAct(second half of W13, first half): [up; gate] rows
SGL_DEVICE float silu_mul(float gate, float up) {
  return __fdividef(gate, 1.0f + __expf(-gate)) * up;
}

namespace host::fp8_block_moe {

// the MoE kernel's dynamic shared memory: as many stages as fit kBudget (+ the runtime 1024-byte alignment)
template <class Sh, uint32_t kBudget>
inline constexpr uint32_t kSmem = sizeof(device::fp8_block_moe::Smem<
                                         Sh::kBlockN,
                                         device::fp8_block_moe::num_stages<Sh::kBlockN, Sh::kFc1KBlocks, kBudget>(),
                                         Sh::kFc1KBlocks>) +
                                  1024;

// the MoE kernel's tensor maps: W13, W2, then the workspace's e4m3 token rows and intermediate rows
template <class Sh>
std::array<CUtensorMap, 4> make_maps(const void* w13, const void* w2, uint8_t* ws, uint64_t x_rows, uint64_t act_rows) {
  constexpr uint32_t kHidden = Sh::kHidden, kInter = Sh::kInter, kE = Sh::kNumExperts;
  const tma::TensorMapParams sw128{.swizzle = CU_TENSOR_MAP_SWIZZLE_128B};
  const auto map_w13 = tma::make_map(
      w13, CU_TENSOR_MAP_DATA_TYPE_UINT8, {kHidden, uint64_t(kE) * 2 * kInter}, {kHidden}, {128, 64}, sw128);
  const auto map_w2 =
      tma::make_map(w2, CU_TENSOR_MAP_DATA_TYPE_UINT8, {kInter, uint64_t(kE) * kHidden}, {kInter}, {128, 128}, sw128);
  return {
      map_w13,
      map_w2,
      tma::make_map(ws + Sh::kX8Offset, CU_TENSOR_MAP_DATA_TYPE_UINT8, {kHidden, x_rows}, {kHidden}, {128, 1}, sw128),
      tma::make_map(
          ws + Sh::kActOffset,
          CU_TENSOR_MAP_DATA_TYPE_UINT8,
          {kInter, act_rows + Sh::kBlockN},
          {kInter},
          {128, Sh::kBlockN},
          sw128),
  };
}

// one CTA per SM, the PDL secondary of the routing kernel
template <auto kKernel>
void launch(
    DLDevice dev, uint32_t smem, const std::array<CUtensorMap, 4>& maps, const device::fp8_block_moe::Params& params) {
  constexpr uint32_t kThreads = device::fp8_block_moe::kThreads;
  const uint32_t num_sms = runtime::get_sm_count(dev.device_id);
  runtime::set_max_dynamic_smem_per_device<kKernel>(dev, smem);
  const uint32_t grid = num_sms * runtime::get_blocks_per_sm(kKernel, kThreads, smem);
  LaunchKernel(grid, kThreads, dev, smem).enable_pdl(true)(kKernel, maps[0], maps[1], maps[2], maps[3], params);
}

}  // namespace host::fp8_block_moe

// One call: the routing + MXFP8 quant kernel then the MoE kernel, each the PDL secondary of the one before. Outputs:
// gemm2_out [>= T * top-k, H] bf16 permuted FC2 rows and expanded_idx [T * top-k] (row of slot (t, k), -1 when the id
// is not one of the E local experts [expert_offset, expert_offset + E)). With `topk_weights`, `topk_ids` is the packed
// (id << 16) | bf16(weight) form and the weights are written there. `workspace` holds no state across calls.
template <
    uint32_t kNumExperts,
    uint32_t kTopK,
    uint32_t kHidden,
    uint32_t kInter,
    uint32_t kBlockN,
    uint32_t kFc1Prefetch,
    uint32_t kFc2Prefetch,
    auto kAct,
    bool kFlashInferQuant = false>
struct FP8BlockDecodeMoE {
  using Sh = device::fp8_block_moe::Shape<kNumExperts, kTopK, kHidden, kInter, kBlockN>;

  static int64_t workspace_bytes() {
    return static_cast<int64_t>(Sh::kWorkspaceBytes);
  }

  static void
  run(tvm::ffi::TensorView x,
      tvm::ffi::TensorView topk_ids,
      tvm::ffi::TensorView w13,
      tvm::ffi::TensorView w13_scale,
      tvm::ffi::TensorView w2,
      tvm::ffi::TensorView w2_scale,
      int64_t expert_offset,
      tvm::ffi::TensorView workspace,
      tvm::ffi::TensorView gemm2_out,
      tvm::ffi::TensorView expanded_idx,
      tvm::ffi::Optional<tvm::ffi::TensorView> topk_weights) {
    using namespace host;
    using namespace device::fp8_block_moe;
    auto T = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({T, kHidden}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(x);
    TensorMatcher({T, kTopK}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
    TensorMatcher({kNumExperts, 2 * kInter, kHidden})
        .with_dtype<uint8_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(w13);
    TensorMatcher({kNumExperts, kHidden, kInter})
        .with_dtype<uint8_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(w2);
    TensorMatcher({kNumExperts, 2 * kInter, kHidden / 32}).with_dtype<uint8_t>().with_device(device).verify(w13_scale);
    TensorMatcher({kNumExperts, kHidden, kInter / 32}).with_dtype<uint8_t>().with_device(device).verify(w2_scale);
    for (const auto* t : {&w13_scale, &w2_scale}) {
      CHECK_HOST(reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0) << "MXFP8 scale atoms are not 16-byte aligned";
    }
    TensorMatcher({static_cast<int64_t>(Sh::kWorkspaceBytes)})
        .with_dtype<uint8_t>()
        .with_device(device)
        .ensure_alignment(256)
        .verify(workspace);
    TensorMatcher({-1, kHidden}).with_dtype<bf16_t>().with_device(device).verify(gemm2_out);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).ensure_alignment(16).verify(expanded_idx);
    CHECK_HOST(reinterpret_cast<uintptr_t>(topk_ids.data_ptr()) % 16 == 0) << "topk_ids is not 16-byte aligned";
    const auto num_tokens = static_cast<uint32_t>(T.unwrap());
    CHECK_HOST(num_tokens >= 1 && num_tokens <= kMaxM) << "num_tokens = " << num_tokens;
    CHECK_HOST(expanded_idx.size(0) == num_tokens * kTopK) << "expanded_idx holds " << expanded_idx.size(0);
    CHECK_HOST(gemm2_out.size(0) >= num_tokens * kTopK) << "gemm2_out holds " << gemm2_out.size(0) << " rows";
    CHECK_HOST(expert_offset >= 0 && expert_offset < (int64_t{1} << 30)) << "expert_offset = " << expert_offset;
    const bool packed = topk_weights.has_value();
    if (packed) {
      TensorMatcher({T, kTopK}).with_dtype<bf16_t>().with_device(device).verify(topk_weights.value());
      CHECK_HOST(reinterpret_cast<uintptr_t>(topk_weights.value().data_ptr()) % 8 == 0);
    }
    const DLDevice dev = device.unwrap();

    const auto ws = static_cast<uint8_t*>(workspace.data_ptr());
    const auto counters = reinterpret_cast<uint32_t*>(ws + Sh::kCountersOffset);
    const auto vinfo = reinterpret_cast<uint32_t*>(ws + Sh::kVInfoOffset);
    const auto token_bits = reinterpret_cast<uint32_t*>(ws + Sh::kTokenBitsOffset);
    const auto x_words = static_cast<const uint32_t*>(x.data_ptr());

    const RouteParams route_params{
        .topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
        .topk_weights = packed ? static_cast<uint16_t*>(topk_weights.value().data_ptr()) : nullptr,
        .expanded_idx = static_cast<int32_t*>(expanded_idx.data_ptr()),
        .token_bits = token_bits,
        .vinfo = vinfo,
        .counters = counters,
        .num_tokens = num_tokens,
        .expert_offset = static_cast<uint32_t>(expert_offset),
    };
    const uint32_t num_words = div_ceil(num_tokens, 32u);
    const auto pick = [&]<uint32_t kWords>() {
      return packed ? route_amax_kernel<Sh, true, kWords, kFlashInferQuant>
                    : route_amax_kernel<Sh, false, kWords, kFlashInferQuant>;
    };
    const auto route = num_words <= 1   ? pick.template operator()<1>()
                       : num_words <= 2 ? pick.template operator()<2>()
                       : num_words <= 4 ? pick.template operator()<4>()
                                        : pick.template operator()<kMaxWords>();
    LaunchKernel(2 + num_tokens, kRouteThreads, dev)
        .enable_pdl(true)(route, route_params, x_words, ws + Sh::kX8Offset, ws + Sh::kXSfOffset);

    constexpr uint32_t kBudget = kSmemBudget;
    constexpr uint32_t kSmem = host::fp8_block_moe::kSmem<Sh, kBudget>;
    static_assert(kSmem <= kBudget, "smem");
    constexpr auto kernel = moe_kernel<Sh, kFc1Prefetch, kFc2Prefetch, kAct, kBudget, kFlashInferQuant>;
    const Params params{
        .token_bits = token_bits,
        .vinfo = vinfo,
        .act = ws + Sh::kActOffset,
        .gemm2_out = static_cast<bf16_t*>(gemm2_out.data_ptr()),
        .counters = counters,
        .x_sf = ws + Sh::kXSfOffset,
        .act_sf = ws + Sh::kActSfOffset,
        .w13_sf = static_cast<const uint8_t*>(w13_scale.data_ptr()),
        .w2_sf = static_cast<const uint8_t*>(w2_scale.data_ptr()),
    };
    host::fp8_block_moe::launch<kernel>(
        dev,
        kSmem,
        host::fp8_block_moe::make_maps<Sh>(w13.data_ptr(), w2.data_ptr(), ws, num_tokens, num_tokens * kTopK),
        params);
  }

  static void run_fused_router(
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView scores,
      tvm::ffi::TensorView bias,
      tvm::ffi::TensorView w13,
      tvm::ffi::TensorView w13_scale,
      tvm::ffi::TensorView w2,
      tvm::ffi::TensorView w2_scale,
      int64_t expert_offset,
      double routed_scaling_factor,
      bool renormalize,
      bool apply_scale,
      tvm::ffi::TensorView workspace,
      tvm::ffi::TensorView gemm2_out,
      tvm::ffi::TensorView expanded_idx,
      tvm::ffi::TensorView topk_weights) {
    using namespace host;
    using namespace device::fp8_block_moe;
    if constexpr (kNumExperts % 32 != 0 || kTopK > 32 || kFusedRouterSmemBytes<Sh, kMaxWords> > kRouteStaticSmemLimit) {
      CHECK_HOST(false)
          << "run_fused_router requires kNumExperts % 32 == 0, kTopK <= 32, and fused-router static smem <= 48 KiB";
    } else {
      auto T = SymbolicSize{"num_tokens"};
      auto device = SymbolicDevice{};
      device.set_options<kDLCUDA>();
      auto score_dtype = SymbolicDType{};
      TensorMatcher({T, kHidden}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(x);
      TensorMatcher({T, kNumExperts})
          .with_dtype<bf16_t, fp32_t>(score_dtype)
          .with_device(device)
          .with_strides({-1, 1})
          .verify(scores);
      TensorMatcher({kNumExperts}).with_dtype<fp32_t>().with_strides({1}).with_device(device).verify(bias);
      TensorMatcher({kNumExperts, 2 * kInter, kHidden})
          .with_dtype<uint8_t>()
          .with_device(device)
          .ensure_alignment(16)
          .verify(w13);
      TensorMatcher({kNumExperts, kHidden, kInter})
          .with_dtype<uint8_t>()
          .with_device(device)
          .ensure_alignment(16)
          .verify(w2);
      TensorMatcher({kNumExperts, 2 * kInter, kHidden / 32})
          .with_dtype<uint8_t>()
          .with_device(device)
          .verify(w13_scale);
      TensorMatcher({kNumExperts, kHidden, kInter / 32}).with_dtype<uint8_t>().with_device(device).verify(w2_scale);
      for (const auto* t : {&w13_scale, &w2_scale}) {
        CHECK_HOST(reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0) << "MXFP8 scale atoms are not 16-byte aligned";
      }
      TensorMatcher({static_cast<int64_t>(Sh::kWorkspaceBytes)})
          .with_dtype<uint8_t>()
          .with_device(device)
          .ensure_alignment(256)
          .verify(workspace);
      TensorMatcher({-1, kHidden}).with_dtype<bf16_t>().with_device(device).verify(gemm2_out);
      TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).ensure_alignment(16).verify(expanded_idx);
      TensorMatcher({T, kTopK}).with_dtype<fp32_t>().with_strides({kTopK, 1}).with_device(device).verify(topk_weights);
      const auto num_tokens = static_cast<uint32_t>(T.unwrap());
      CHECK_HOST(num_tokens >= 1 && num_tokens <= kMaxM) << "num_tokens = " << num_tokens;
      CHECK_HOST(expanded_idx.size(0) == num_tokens * kTopK) << "expanded_idx holds " << expanded_idx.size(0);
      CHECK_HOST(gemm2_out.size(0) >= num_tokens * kTopK) << "gemm2_out holds " << gemm2_out.size(0) << " rows";
      CHECK_HOST(expert_offset >= 0 && expert_offset < (int64_t{1} << 30)) << "expert_offset = " << expert_offset;
      const DLDevice dev = device.unwrap();

      const auto ws = static_cast<uint8_t*>(workspace.data_ptr());
      const auto counters = reinterpret_cast<uint32_t*>(ws + Sh::kCountersOffset);
      const auto vinfo = reinterpret_cast<uint32_t*>(ws + Sh::kVInfoOffset);
      const auto token_bits = reinterpret_cast<uint32_t*>(ws + Sh::kTokenBitsOffset);
      const auto x_words = static_cast<const uint32_t*>(x.data_ptr());

      const RouteParams route_params{
          .topk_ids = nullptr,
          .topk_weights = nullptr,
          .expanded_idx = static_cast<int32_t*>(expanded_idx.data_ptr()),
          .token_bits = token_bits,
          .vinfo = vinfo,
          .counters = counters,
          .num_tokens = num_tokens,
          .expert_offset = static_cast<uint32_t>(expert_offset),
      };
      const FusedRouterParams router_params{
          .scores = scores.data_ptr(),
          .bias = static_cast<const float*>(bias.data_ptr()),
          .topk_weights = static_cast<float*>(topk_weights.data_ptr()),
          .score_stride = scores.stride(0),
          .routed_scaling_factor = static_cast<float>(routed_scaling_factor),
          .renormalize = renormalize,
          .apply_scale = apply_scale,
      };
      const uint32_t num_words = div_ceil(num_tokens, 32u);
      const bool is_fp32 = score_dtype.is_type<fp32_t>();
      const auto launch_route = [&]<typename TScore>() {
        const auto route = num_words <= 1   ? route_fused_sigmoid_amax_kernel<Sh, TScore, 1>
                           : num_words <= 2 ? route_fused_sigmoid_amax_kernel<Sh, TScore, 2>
                           : num_words <= 4 ? route_fused_sigmoid_amax_kernel<Sh, TScore, 4>
                                            : route_fused_sigmoid_amax_kernel<Sh, TScore, kMaxWords>;
        LaunchKernel(2 + num_tokens, kRouteThreads, dev)
            .enable_pdl(true)(route, route_params, router_params, x_words, ws + Sh::kX8Offset, ws + Sh::kXSfOffset);
      };
      if (is_fp32) {
        launch_route.template operator()<fp32_t>();
      } else {
        launch_route.template operator()<bf16_t>();
      }

      constexpr uint32_t kBudget = kSmemBudget;
      constexpr uint32_t kSmem = host::fp8_block_moe::kSmem<Sh, kBudget>;
      static_assert(kSmem <= kBudget, "smem");
      constexpr auto kernel = moe_kernel<Sh, kFc1Prefetch, kFc2Prefetch, kAct, kBudget>;
      const Params params{
          .token_bits = token_bits,
          .vinfo = vinfo,
          .act = ws + Sh::kActOffset,
          .gemm2_out = static_cast<bf16_t*>(gemm2_out.data_ptr()),
          .counters = counters,
          .x_sf = ws + Sh::kXSfOffset,
          .act_sf = ws + Sh::kActSfOffset,
          .w13_sf = static_cast<const uint8_t*>(w13_scale.data_ptr()),
          .w2_sf = static_cast<const uint8_t*>(w2_scale.data_ptr()),
      };
      host::fp8_block_moe::launch<kernel>(
          dev,
          kSmem,
          host::fp8_block_moe::make_maps<Sh>(w13.data_ptr(), w2.data_ptr(), ws, num_tokens, num_tokens * kTopK),
          params);
    }
  }
};

template <
    uint32_t kNumExperts,
    uint32_t kTopK,
    uint32_t kHidden,
    uint32_t kInter,
    uint32_t kBlockN,
    uint32_t kFc1Prefetch,
    uint32_t kFc2Prefetch,
    auto kAct>
struct FP8BlockDecodeMoEFusedShared {
  using Sh = device::fp8_block_moe::Shape<kNumExperts, kTopK, kHidden, kInter, kBlockN, true>;

  static int64_t workspace_bytes() {
    return static_cast<int64_t>(Sh::kWorkspaceBytes);
  }

  static std::array<CUtensorMap, 2> make_shared_maps(const void* sh_w13, const void* sh_w2) {
    const host::tma::TensorMapParams sw128{.swizzle = CU_TENSOR_MAP_SWIZZLE_128B};
    return {
        host::tma::make_map(
            sh_w13, CU_TENSOR_MAP_DATA_TYPE_UINT8, {kHidden, uint64_t(2) * kInter}, {kHidden}, {128, 64}, sw128),
        host::tma::make_map(sh_w2, CU_TENSOR_MAP_DATA_TYPE_UINT8, {kInter, kHidden}, {kInter}, {128, 128}, sw128),
    };
  }

  static void launch_moe(
      DLDevice dev,
      const void* w13_ptr,
      const void* w2_ptr,
      const void* sh_w13_ptr,
      const void* sh_w2_ptr,
      uint8_t* ws,
      uint32_t num_tokens,
      const device::fp8_block_moe::Params& params) {
    using namespace host;
    using namespace device::fp8_block_moe;
    constexpr uint32_t kBudget = kSmemBudget;
    constexpr uint32_t kSmem = host::fp8_block_moe::kSmem<Sh, kBudget>;
    static_assert(kSmem <= kBudget, "smem");
    constexpr auto kernel = moe_fused_shared_kernel<Sh, kFc1Prefetch, kFc2Prefetch, kAct, kBudget>;
    const uint32_t total_rows = num_tokens * (kTopK + 1u);
    const auto maps = host::fp8_block_moe::make_maps<Sh>(w13_ptr, w2_ptr, ws, num_tokens, total_rows);
    const auto sh_maps = make_shared_maps(sh_w13_ptr, sh_w2_ptr);
    runtime::set_max_dynamic_smem_per_device<kernel>(dev, kSmem);
    const uint32_t num_sms = runtime::get_sm_count(dev.device_id);
    const uint32_t grid = num_sms * runtime::get_blocks_per_sm(kernel, kThreads, kSmem);
    LaunchKernel(grid, kThreads, dev, kSmem)
        .enable_pdl(true)(kernel, maps[0], maps[1], maps[2], maps[3], sh_maps[0], sh_maps[1], params);
  }

  template <typename TScore, bool kFusedRouter, bool kPacked>
  static void launch_route(
      DLDevice dev,
      uint32_t num_tokens,
      const device::fp8_block_moe::RouteParams& route_params,
      const device::fp8_block_moe::FusedRouterParams& router_params,
      const uint32_t* x_words,
      uint8_t* x8,
      uint8_t* x_sf) {
    using namespace host;
    using namespace device::fp8_block_moe;
    const uint32_t num_words = div_ceil(num_tokens, 32u);
    constexpr uint32_t kSmallThreads = (kNumExperts <= 256 && kTopK <= 8) ? 256u : kRouteThreads;
    if (num_words <= 1) {
      constexpr auto route = route_fused_shared_amax_kernel<Sh, TScore, 1, kSmallThreads, kFusedRouter, kPacked, true>;
      LaunchKernel(2 + num_tokens, kSmallThreads, dev)
          .enable_pdl(true)(route, route_params, router_params, x_words, x8, x_sf);
    } else if (num_words <= 2) {
      constexpr auto route = route_fused_shared_amax_kernel<Sh, TScore, 2, kRouteThreads, kFusedRouter, kPacked, true>;
      LaunchKernel(2 + num_tokens, kRouteThreads, dev)
          .enable_pdl(true)(route, route_params, router_params, x_words, x8, x_sf);
    } else if (num_words <= 4) {
      constexpr auto route = route_fused_shared_amax_kernel<Sh, TScore, 4, kRouteThreads, kFusedRouter, kPacked, true>;
      LaunchKernel(2 + num_tokens, kRouteThreads, dev)
          .enable_pdl(true)(route, route_params, router_params, x_words, x8, x_sf);
    } else {
      constexpr auto route =
          route_fused_shared_amax_kernel<Sh, TScore, kMaxWords, kRouteThreads, kFusedRouter, kPacked, true>;
      LaunchKernel(2 + num_tokens, kRouteThreads, dev)
          .enable_pdl(true)(route, route_params, router_params, x_words, x8, x_sf);
    }
  }

  static void run_shared(
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView topk_ids,
      tvm::ffi::TensorView w13,
      tvm::ffi::TensorView w13_scale,
      tvm::ffi::TensorView w2,
      tvm::ffi::TensorView w2_scale,
      tvm::ffi::TensorView sh_w13,
      tvm::ffi::TensorView sh_w13_scale,
      tvm::ffi::TensorView sh_w2,
      tvm::ffi::TensorView sh_w2_scale,
      int64_t expert_offset,
      tvm::ffi::TensorView workspace,
      tvm::ffi::TensorView gemm2_out,
      tvm::ffi::TensorView expanded_idx,
      tvm::ffi::Optional<tvm::ffi::TensorView> topk_weights) {
    using namespace host;
    using namespace device::fp8_block_moe;
    auto T = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({T, kHidden}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(x);
    TensorMatcher({T, kTopK}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
    TensorMatcher({kNumExperts, 2 * kInter, kHidden})
        .with_dtype<uint8_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(w13);
    TensorMatcher({kNumExperts, kHidden, kInter})
        .with_dtype<uint8_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(w2);
    TensorMatcher({kNumExperts, 2 * kInter, kHidden / 32}).with_dtype<uint8_t>().with_device(device).verify(w13_scale);
    TensorMatcher({kNumExperts, kHidden, kInter / 32}).with_dtype<uint8_t>().with_device(device).verify(w2_scale);
    TensorMatcher({2 * kInter, kHidden}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(sh_w13);
    TensorMatcher({kHidden, kInter}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(sh_w2);
    TensorMatcher({2 * kInter, kHidden / 32}).with_dtype<uint8_t>().with_device(device).verify(sh_w13_scale);
    TensorMatcher({kHidden, kInter / 32}).with_dtype<uint8_t>().with_device(device).verify(sh_w2_scale);
    TensorMatcher({static_cast<int64_t>(Sh::kWorkspaceBytes)})
        .with_dtype<uint8_t>()
        .with_device(device)
        .ensure_alignment(256)
        .verify(workspace);
    TensorMatcher({-1, kHidden}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(gemm2_out);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).ensure_alignment(16).verify(expanded_idx);
    CHECK_HOST(reinterpret_cast<uintptr_t>(topk_ids.data_ptr()) % 16 == 0) << "topk_ids is not 16-byte aligned";
    const auto num_tokens = static_cast<uint32_t>(T.unwrap());
    const uint32_t need_rows = num_tokens * (kTopK + 1u);
    CHECK_HOST(num_tokens >= 1 && num_tokens <= kMaxM) << "num_tokens = " << num_tokens;
    CHECK_HOST(expanded_idx.size(0) == num_tokens * kTopK);
    CHECK_HOST(gemm2_out.size(0) >= need_rows);
    CHECK_HOST(expert_offset >= 0);
    const DLDevice dev = device.unwrap();
    uint16_t* tw_ptr = nullptr;
    if (topk_weights.has_value()) {
      TensorMatcher({T, kTopK}).with_dtype<bf16_t>().with_device(device).verify(topk_weights.value());
      CHECK_HOST(reinterpret_cast<uintptr_t>(topk_weights.value().data_ptr()) % 8 == 0);
      tw_ptr = static_cast<uint16_t*>(topk_weights.value().data_ptr());
    }

    const auto ws = static_cast<uint8_t*>(workspace.data_ptr());
    const auto counters = reinterpret_cast<uint32_t*>(ws + Sh::kCountersOffset);
    const auto vinfo = reinterpret_cast<uint32_t*>(ws + Sh::kVInfoOffset);
    const auto token_bits = reinterpret_cast<uint32_t*>(ws + Sh::kTokenBitsOffset);
    const auto x_words = static_cast<const uint32_t*>(x.data_ptr());

    const RouteParams route_params{
        .topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
        .topk_weights = tw_ptr,
        .expanded_idx = static_cast<int32_t*>(expanded_idx.data_ptr()),
        .token_bits = token_bits,
        .vinfo = vinfo,
        .counters = counters,
        .num_tokens = num_tokens,
        .expert_offset = static_cast<uint32_t>(expert_offset),
    };
    const FusedRouterParams dummy_rp{};
    if (tw_ptr != nullptr) {
      launch_route<float, false, true>(
          dev, num_tokens, route_params, dummy_rp, x_words, ws + Sh::kX8Offset, ws + Sh::kXSfOffset);
    } else {
      launch_route<float, false, false>(
          dev, num_tokens, route_params, dummy_rp, x_words, ws + Sh::kX8Offset, ws + Sh::kXSfOffset);
    }

    const Params params{
        .token_bits = token_bits,
        .vinfo = vinfo,
        .act = ws + Sh::kActOffset,
        .gemm2_out = static_cast<bf16_t*>(gemm2_out.data_ptr()),
        .counters = counters,
        .x_sf = ws + Sh::kXSfOffset,
        .act_sf = ws + Sh::kActSfOffset,
        .w13_sf = static_cast<const uint8_t*>(w13_scale.data_ptr()),
        .w2_sf = static_cast<const uint8_t*>(w2_scale.data_ptr()),
        .sh_w13_sf = static_cast<const uint8_t*>(sh_w13_scale.data_ptr()),
        .sh_w2_sf = static_cast<const uint8_t*>(sh_w2_scale.data_ptr()),
    };
    launch_moe(dev, w13.data_ptr(), w2.data_ptr(), sh_w13.data_ptr(), sh_w2.data_ptr(), ws, num_tokens, params);
  }

  static void run_fused_router_shared(
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView scores,
      tvm::ffi::TensorView bias,
      tvm::ffi::TensorView w13,
      tvm::ffi::TensorView w13_scale,
      tvm::ffi::TensorView w2,
      tvm::ffi::TensorView w2_scale,
      tvm::ffi::TensorView sh_w13,
      tvm::ffi::TensorView sh_w13_scale,
      tvm::ffi::TensorView sh_w2,
      tvm::ffi::TensorView sh_w2_scale,
      double routed_scaling_factor,
      bool renormalize,
      bool apply_scale,
      int64_t expert_offset,
      tvm::ffi::TensorView workspace,
      tvm::ffi::TensorView gemm2_out,
      tvm::ffi::TensorView expanded_idx,
      tvm::ffi::TensorView topk_weights) {
    using namespace host;
    using namespace device::fp8_block_moe;
    if constexpr (kNumExperts % 32 != 0 || kTopK > 32 || kFusedRouterSmemBytes<Sh, kMaxWords> > kRouteStaticSmemLimit) {
      CHECK_HOST(false) << "run_fused_router_shared requires kNumExperts % 32 == 0, kTopK <= 32, and fused-router "
                           "static smem <= 48 KiB";
    } else {
      auto T = SymbolicSize{"num_tokens"};
      auto device = SymbolicDevice{};
      device.set_options<kDLCUDA>();
      auto score_dtype = SymbolicDType{};
      TensorMatcher({T, kHidden}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(x);
      TensorMatcher({T, kNumExperts})
          .with_dtype<bf16_t, fp32_t>(score_dtype)
          .with_device(device)
          .with_strides({-1, 1})
          .verify(scores);
      TensorMatcher({kNumExperts}).with_dtype<fp32_t>().with_strides({1}).with_device(device).verify(bias);
      TensorMatcher({kNumExperts, 2 * kInter, kHidden})
          .with_dtype<uint8_t>()
          .with_device(device)
          .ensure_alignment(16)
          .verify(w13);
      TensorMatcher({kNumExperts, kHidden, kInter})
          .with_dtype<uint8_t>()
          .with_device(device)
          .ensure_alignment(16)
          .verify(w2);
      TensorMatcher({kNumExperts, 2 * kInter, kHidden / 32})
          .with_dtype<uint8_t>()
          .with_device(device)
          .verify(w13_scale);
      TensorMatcher({kNumExperts, kHidden, kInter / 32}).with_dtype<uint8_t>().with_device(device).verify(w2_scale);
      TensorMatcher({2 * kInter, kHidden})
          .with_dtype<uint8_t>()
          .with_device(device)
          .ensure_alignment(16)
          .verify(sh_w13);
      TensorMatcher({kHidden, kInter}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(sh_w2);
      TensorMatcher({2 * kInter, kHidden / 32}).with_dtype<uint8_t>().with_device(device).verify(sh_w13_scale);
      TensorMatcher({kHidden, kInter / 32}).with_dtype<uint8_t>().with_device(device).verify(sh_w2_scale);
      TensorMatcher({static_cast<int64_t>(Sh::kWorkspaceBytes)})
          .with_dtype<uint8_t>()
          .with_device(device)
          .ensure_alignment(256)
          .verify(workspace);
      TensorMatcher({-1, kHidden}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(gemm2_out);
      TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).ensure_alignment(16).verify(expanded_idx);
      TensorMatcher({T, kTopK}).with_dtype<fp32_t>().with_strides({kTopK, 1}).with_device(device).verify(topk_weights);
      const auto num_tokens = static_cast<uint32_t>(T.unwrap());
      const uint32_t need_rows = num_tokens * (kTopK + 1u);
      CHECK_HOST(num_tokens >= 1 && num_tokens <= kMaxM) << "num_tokens = " << num_tokens;
      CHECK_HOST(expanded_idx.size(0) == num_tokens * kTopK);
      CHECK_HOST(gemm2_out.size(0) >= need_rows);
      CHECK_HOST(expert_offset == 0) << "run_fused_router_shared requires expert_offset == 0";
      const DLDevice dev = device.unwrap();

      const auto ws = static_cast<uint8_t*>(workspace.data_ptr());
      const auto counters = reinterpret_cast<uint32_t*>(ws + Sh::kCountersOffset);
      const auto vinfo = reinterpret_cast<uint32_t*>(ws + Sh::kVInfoOffset);
      const auto token_bits = reinterpret_cast<uint32_t*>(ws + Sh::kTokenBitsOffset);
      const auto x_words = static_cast<const uint32_t*>(x.data_ptr());

      const RouteParams route_params{
          .topk_ids = nullptr,
          .topk_weights = nullptr,
          .expanded_idx = static_cast<int32_t*>(expanded_idx.data_ptr()),
          .token_bits = token_bits,
          .vinfo = vinfo,
          .counters = counters,
          .num_tokens = num_tokens,
          .expert_offset = 0u,
      };
      const FusedRouterParams router_params{
          .scores = scores.data_ptr(),
          .bias = static_cast<const float*>(bias.data_ptr()),
          .topk_weights = static_cast<float*>(topk_weights.data_ptr()),
          .score_stride = scores.stride(0),
          .routed_scaling_factor = static_cast<float>(routed_scaling_factor),
          .renormalize = renormalize,
          .apply_scale = apply_scale,
      };
      if (score_dtype.is_type<fp32_t>()) {
        launch_route<fp32_t, true, false>(
            dev, num_tokens, route_params, router_params, x_words, ws + Sh::kX8Offset, ws + Sh::kXSfOffset);
      } else {
        launch_route<bf16_t, true, false>(
            dev, num_tokens, route_params, router_params, x_words, ws + Sh::kX8Offset, ws + Sh::kXSfOffset);
      }

      const Params params{
          .token_bits = token_bits,
          .vinfo = vinfo,
          .act = ws + Sh::kActOffset,
          .gemm2_out = static_cast<bf16_t*>(gemm2_out.data_ptr()),
          .counters = counters,
          .x_sf = ws + Sh::kXSfOffset,
          .act_sf = ws + Sh::kActSfOffset,
          .w13_sf = static_cast<const uint8_t*>(w13_scale.data_ptr()),
          .w2_sf = static_cast<const uint8_t*>(w2_scale.data_ptr()),
          .sh_w13_sf = static_cast<const uint8_t*>(sh_w13_scale.data_ptr()),
          .sh_w2_sf = static_cast<const uint8_t*>(sh_w2_scale.data_ptr()),
      };
      launch_moe(dev, w13.data_ptr(), w2.data_ptr(), sh_w13.data_ptr(), sh_w2.data_ptr(), ws, num_tokens, params);
    }
  }

  static void run_packed_router_shared(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView packed_ka,
      const tvm::ffi::TensorView w13,
      const tvm::ffi::TensorView w13_scale,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView w2_scale,
      const tvm::ffi::TensorView sh_w13,
      const tvm::ffi::TensorView sh_w13_scale,
      const tvm::ffi::TensorView sh_w2,
      const tvm::ffi::TensorView sh_w2_scale,
      const double routed_scaling_factor,
      const bool renormalize,
      const bool apply_scale,
      const int64_t expert_offset,
      const tvm::ffi::TensorView workspace,
      const tvm::ffi::TensorView gemm2_out,
      const tvm::ffi::TensorView expanded_idx,
      const tvm::ffi::TensorView topk_weights) {
    using namespace host;
    using namespace device::fp8_block_moe;
    if constexpr (kNumExperts % 32 != 0 || kTopK > 32 || kNumExperts > 256 || kTopK > 8) {
      CHECK_HOST(false) << "run_packed_router_shared requires E <= 256 (E % 32 == 0) and topk <= 8";
    } else {
      SymbolicSize T{"num_tokens"};
      SymbolicDevice device;
      TensorMatcher({T, kHidden}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(x);
      TensorMatcher({T, kNumExperts})
          .with_dtype<int64_t>()
          .with_strides({-1, 1})
          .with_device<kDLCUDA>(device)
          .verify(packed_ka);
      TensorMatcher({kNumExperts, 2 * kInter, kHidden})
          .with_dtype<uint8_t>()
          .with_device(device)
          .ensure_alignment(16)
          .verify(w13);
      TensorMatcher({kNumExperts, kHidden, kInter})
          .with_dtype<uint8_t>()
          .with_device(device)
          .ensure_alignment(16)
          .verify(w2);
      TensorMatcher({kNumExperts, 2 * kInter, kHidden / 32})
          .with_dtype<uint8_t>()
          .with_device(device)
          .verify(w13_scale);
      TensorMatcher({kNumExperts, kHidden, kInter / 32}).with_dtype<uint8_t>().with_device(device).verify(w2_scale);
      TensorMatcher({2 * kInter, kHidden})
          .with_dtype<uint8_t>()
          .with_device(device)
          .ensure_alignment(16)
          .verify(sh_w13);
      TensorMatcher({kHidden, kInter}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(sh_w2);
      TensorMatcher({2 * kInter, kHidden / 32}).with_dtype<uint8_t>().with_device(device).verify(sh_w13_scale);
      TensorMatcher({kHidden, kInter / 32}).with_dtype<uint8_t>().with_device(device).verify(sh_w2_scale);
      TensorMatcher({static_cast<int64_t>(Sh::kWorkspaceBytes)})
          .with_dtype<uint8_t>()
          .with_device(device)
          .ensure_alignment(256)
          .verify(workspace);
      TensorMatcher({-1, kHidden}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(gemm2_out);
      TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).ensure_alignment(16).verify(expanded_idx);
      TensorMatcher({T, kTopK}).with_dtype<fp32_t>().with_strides({kTopK, 1}).with_device(device).verify(topk_weights);
      const auto num_tokens = static_cast<uint32_t>(T.unwrap());
      const uint32_t need_rows = num_tokens * (kTopK + 1u);
      CHECK_HOST(num_tokens >= 1 && num_tokens <= 32) << "num_tokens = " << num_tokens;
      CHECK_HOST(expanded_idx.size(0) == num_tokens * kTopK);
      CHECK_HOST(gemm2_out.size(0) >= need_rows);
      CHECK_HOST(expert_offset == 0) << "run_packed_router_shared requires expert_offset == 0";
      const DLDevice dev = device.unwrap();

      const auto ws = static_cast<uint8_t*>(workspace.data_ptr());
      const auto counters = reinterpret_cast<uint32_t*>(ws + Sh::kCountersOffset);
      const auto vinfo = reinterpret_cast<uint32_t*>(ws + Sh::kVInfoOffset);
      const auto token_bits = reinterpret_cast<uint32_t*>(ws + Sh::kTokenBitsOffset);
      const auto x_words = static_cast<const uint32_t*>(x.data_ptr());

      const RouteParams route_params{
          .topk_ids = nullptr,
          .topk_weights = nullptr,
          .expanded_idx = static_cast<int32_t*>(expanded_idx.data_ptr()),
          .token_bits = token_bits,
          .vinfo = vinfo,
          .counters = counters,
          .num_tokens = num_tokens,
          .expert_offset = 0u,
      };
      constexpr uint32_t kSmallThreads = 256u;
      LaunchKernel(1u + num_tokens, kSmallThreads, dev)
          .enable_pdl(true)(
              route_packed_shared_amax_kernel<Sh, kSmallThreads>,
              route_params,
              reinterpret_cast<const uint64_t*>(packed_ka.data_ptr()),
              packed_ka.stride(0),
              static_cast<float*>(topk_weights.data_ptr()),
              x_words,
              ws + Sh::kX8Offset,
              ws + Sh::kXSfOffset,
              static_cast<float>(routed_scaling_factor),
              renormalize,
              apply_scale);

      const Params params{
          .token_bits = token_bits,
          .vinfo = vinfo,
          .act = ws + Sh::kActOffset,
          .gemm2_out = static_cast<bf16_t*>(gemm2_out.data_ptr()),
          .counters = counters,
          .x_sf = ws + Sh::kXSfOffset,
          .act_sf = ws + Sh::kActSfOffset,
          .w13_sf = static_cast<const uint8_t*>(w13_scale.data_ptr()),
          .w2_sf = static_cast<const uint8_t*>(w2_scale.data_ptr()),
          .sh_w13_sf = static_cast<const uint8_t*>(sh_w13_scale.data_ptr()),
          .sh_w2_sf = static_cast<const uint8_t*>(sh_w2_scale.data_ptr()),
      };
      launch_moe(dev, w13.data_ptr(), w2.data_ptr(), sh_w13.data_ptr(), sh_w2.data_ptr(), ws, num_tokens, params);
    }
  }
};

}  // namespace sglang
