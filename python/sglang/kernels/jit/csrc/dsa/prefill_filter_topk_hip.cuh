// DSA prefill indexer top-2048 on gfx950 without the [rows, keys] logits matrix.
//
// The dense path scores every (query row, key) pair into an fp32 matrix (AITER's FlyDSL
// fp8_mqa_logits) and then selects each row's top-k from it (dsa_topk_coop.cuh): the matrix is
// written once and read twice. Here the same scores are filtered while they are still in
// registers:
//
//   1. score_kernel<RPW, false, kFma>  scores a strided sample of each row's keys (dense, small).
//   2. sample_threshold_kernel         sets a per-row threshold T from that sample, low enough that
//                                      the row's top-k all reach it (`sigmas`).
//   3. score_kernel<RPW, true, kFma>   scores every key and keeps (position, score) with score >= T.
//   4. candidate_topk_kernel           selects the exact top-k of the kept candidates.
//
// A row whose candidates do not contain its top-k (fewer than k reached T) or do not fit its
// slab is redone by its select block: the same select over every key of the row, rescoring
// the row once per radix round. So the result is the exact top-k whatever the sample says,
// with no host read; such rows are rare (`sigmas`) and cost about a millisecond each.
//
// The scoring launches run several times more blocks than the device holds at once (the key
// window of a row group is cut into `splits` shares, a block each): short blocks keep every
// SIMD fed to the end of the launch, where a few long ones leave a tail.
//
// The scores are bit-identical to the FlyDSL mfma32x32x64 fp8_mqa_logits kernel: the same
// scaled MFMA per (64 dims, 32 heads x 32 keys), then per lane a head sum that AITER builds
// fast-math, so its rounding is whatever the FlyDSL compiler emits (kFma):
//   false: s = relu(a[0]) w[0]; s = s + relu(a[j]) w[j] (j = 1..15)
//   true:  s = relu(a[1]) w[1]; s = fma(relu(a[j]), w[j], s) (j = 0, 2, 3, .., 15)
// then s = s * key_scale and logit = s(heads 0-3, 8-11, ..) + s(heads 4-7, 12-15, ..) across
// the two lane halves. Nothing else is contracted or reordered: build with -ffp-contract=off
// (-fno-honor-nans only drops the NaN quieting ahead of each relu).
//
// Selection order is (score descending, position ascending), so equal scores at the k-th
// place resolve to the lowest positions: the selected set is a function of the inputs. The
// order of a row's output slots is not (atomics), as in the dense path.

#pragma once

#ifndef USE_ROCM
#error "prefill_filter_topk_hip.cuh targets gfx950: scaled CDNA4 MFMA and wave64"
#endif

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <hip/hip_runtime.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

namespace prefill_filter_topk_hip_detail {

typedef __attribute__((__vector_size__(8 * sizeof(int)))) int i32x8;
typedef __attribute__((__vector_size__(4 * sizeof(int)))) int i32x4;
typedef __attribute__((__vector_size__(2 * sizeof(int)))) int i32x2;
typedef __attribute__((__vector_size__(4 * sizeof(float)))) float f32x4;
typedef __attribute__((__vector_size__(2 * sizeof(float)))) float f32x2;
typedef __attribute__((__vector_size__(16 * sizeof(float)))) float f32x16;

constexpr int kHeads = 32;
constexpr int kDim = 128;
// keys per MFMA tile
constexpr int kTile = 32;
// candidates of one row: its slab, and what the select holds in LDS
constexpr int kCandCap = 8192;
// candidates a wave stages per row in LDS before one atomic claims their slab range
constexpr int kStage = 128;
constexpr int kRadix = 256;

union V8 {
  i32x8 v;
  i32x4 h[2];
};

__device__ __forceinline__ uint32_t order_key32(float x) {
  const uint32_t bits = __float_as_uint(x);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ float key32_to_float(uint32_t key) {
  return __uint_as_float((key & 0x80000000u) ? (key & 0x7fffffffu) : ~key);
}

// lane l reads lane l ^ 32 (v_permlane32_swap)
__device__ __forceinline__ float xor32(float x, int lane) {
  const int v = __builtin_bit_cast(int, x);
  const i32x2 r = __builtin_amdgcn_permlane32_swap(v, v, false, false);
  return __builtin_bit_cast(float, (lane & 32) ? r[0] : r[1]);
}

// The bin b of hist[0, 256) with above(b) < want <= above(b) + hist[b], above(b) the count
// in the bins over b, by the first Threads (64 to 256) threads of the block, 256 / Threads
// bins each. The caller synchronises on `hist` before and on the results after.
template <int Threads>
__device__ __forceinline__ void
find_bin(const uint32_t* hist, uint32_t* scratch, uint32_t want, uint32_t* out_bin, uint32_t* out_above) {
  constexpr uint32_t kPer = kRadix / Threads;
  constexpr uint32_t kWaves = Threads / 64;
  const uint32_t tx = threadIdx.x;
  const bool on = tx < static_cast<uint32_t>(Threads);
  const uint32_t lane = tx & 63, wave = tx >> 6;
  uint32_t local[kPer];
  uint32_t mine = 0;
#pragma unroll
  for (uint32_t b = 0; b < kPer; ++b) {
    local[b] = on ? hist[tx * kPer + b] : 0u;
    mine += local[b];
  }
  const uint32_t incl = device::warp::inclusive_sum<64>(mine, lane);
  if (on && lane == 63) scratch[wave] = incl;
  __syncthreads();
  if (on) {
    uint32_t base = 0, total = 0;
#pragma unroll
    for (uint32_t w = 0; w < kWaves; ++w) {
      const uint32_t t = scratch[w];
      if (w < wave) base += t;
      total += t;
    }
    uint32_t running = base + incl - mine;
#pragma unroll
    for (uint32_t b = 0; b < kPer; ++b) {
      running += local[b];
      const uint32_t above = total - running;
      if (above < want && above + local[b] >= want) {
        *out_bin = tx * kPer + b;
        *out_above = above;
      }
    }
  }
}

// A query row's operands as one lane holds them: 2 x 32 bytes of q for head lane % 32 (dims
// (lane / 32) * 32 on, of each 64-dim half) and the weights of the lane's 16 accumulator
// elements, element j being head (j / 4) * 8 + (lane / 32) * 4 + j % 4.
struct RowOperands {
  V8 qa[2];
  f32x2 w[8];
};

__device__ __forceinline__ void
load_row(RowOperands& row, const uint8_t* __restrict__ q, const float* __restrict__ wgt, int index, int lane) {
  const int n = lane & 31, g = lane >> 5;
  const uint8_t* qp = q + (static_cast<size_t>(index) * kHeads + n) * kDim + g * 32;
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    row.qa[kk].h[0] = *reinterpret_cast<const i32x4*>(qp + kk * 64);
    row.qa[kk].h[1] = *reinterpret_cast<const i32x4*>(qp + kk * 64 + 16);
  }
  const float* wp = wgt + static_cast<size_t>(index) * kHeads + g * 4;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const f32x4 w4 = *reinterpret_cast<const f32x4*>(wp + m * 8);
    row.w[2 * m] = __builtin_shufflevector(w4, w4, 0, 1);
    row.w[2 * m + 1] = __builtin_shufflevector(w4, w4, 2, 3);
  }
}

// One lane's 32 bytes of each 64-dim half of key min((tile * 32 + lane % 32) * stride,
// n_kv - 1), and the key's scale.
__device__ __forceinline__ void load_tile(
    V8& b0,
    V8& b1,
    float& scale,
    const uint8_t* __restrict__ kv,
    const float* __restrict__ kscale,
    int tile,
    int stride,
    int n_kv,
    int lane) {
  const int col = min((tile * kTile + (lane & 31)) * stride, n_kv - 1);
  const uint8_t* kp = kv + static_cast<size_t>(col) * kDim + (lane >> 5) * 32;
  b0.h[0] = *reinterpret_cast<const i32x4*>(kp);
  b0.h[1] = *reinterpret_cast<const i32x4*>(kp + 16);
  b1.h[0] = *reinterpret_cast<const i32x4*>(kp + 64);
  b1.h[1] = *reinterpret_cast<const i32x4*>(kp + 80);
  scale = kscale[col];
}

__device__ __forceinline__ f32x16 mfma_fp8(const V8& a, const V8& b, f32x16 c) {
  return __builtin_amdgcn_mfma_scale_f32_32x32x64_f8f6f4(a.v, b.v, c, 0, 0, 0, 0x7f7f7f7f, 0, 0x7f7f7f7f);
}

// The row's score of the lane's key from its 32 x 32 accumulator tile: FlyDSL's rounding
// order, see the top of the file. Both lanes of a key (lane, lane ^ 32) return it.
template <bool kFma>
__device__ __forceinline__ float lane_score(const f32x16& acc, const f32x2* w, float scale, int lane) {
#pragma clang fp contract(off)
  float s = 0.f;
  if constexpr (kFma) {
    // FlyDSL's order: v_mul_f32 of element 1, then v_fmac_f32 of elements 0, 2, 3, .., 15
    s = fmaxf(acc[1], 0.f) * w[0][1];
    s = fmaf(fmaxf(acc[0], 0.f), w[0][0], s);
#pragma unroll
    for (int j = 2; j < 16; ++j)
      s = fmaf(fmaxf(acc[j], 0.f), w[j / 2][j % 2], s);
  } else {
    // pairs so the products are packed multiplies (v_pk_mul_f32); the sum stays in element order
#pragma unroll
    for (int m = 0; m < 8; ++m) {
      const f32x2 pair = {fmaxf(acc[2 * m], 0.f), fmaxf(acc[2 * m + 1], 0.f)};
      const f32x2 p = pair * w[m];
      s = m == 0 ? p[0] : s + p[0];
      s = s + p[1];
    }
  }
  s = s * scale;
  return s + xor32(s, lane);
}

// One wave per block scores RPW query rows against one of `splits` shares of the tiles of
// their (union) key window. Slot j of the scan is key j * stride; a tile is 32 slots.
//   FILTER false: sample[row, j] = score for the row's slots (stride > 1: the sample).
//   FILTER true:  stride 1; (position - ks[row], score) with score >= thr[row] is appended to
//                 the row's slab, cnt[row] counts them (past kCandCap too). cnt starts at 0.
template <int RPW, bool FILTER, bool kFma>
__global__ __launch_bounds__(64) void score_kernel(
    const uint8_t* __restrict__ q,
    const uint8_t* __restrict__ kv,
    const float* __restrict__ kscale,
    const float* __restrict__ wgt,
    const int32_t* __restrict__ ks,
    const int32_t* __restrict__ ke,
    int rows,
    int n_kv,
    int stride,
    float* __restrict__ sample,
    int64_t sample_stride,
    const float* __restrict__ thr,
    uint64_t* __restrict__ cand,
    uint32_t* __restrict__ cnt_out,
    int splits) {
#pragma clang fp contract(off)
  __shared__ uint64_t s_stage[FILTER ? RPW * kStage : 1];
  const int lane = threadIdx.x;
  const int n = lane & 31, g = lane >> 5;
  // block b: split b % splits of row group b / splits, the longest windows first
  const int groups = (rows + RPW - 1) / RPW;
  const int y = blockIdx.x % splits;
  const int row0 = (groups - 1 - static_cast<int>(blockIdx.x / splits)) * RPW;

  RowOperands ops[RPW];
  int rs[RPW], re[RPW];
  float t_row[RPW];
  uint32_t cnt[RPW];
  int u0 = n_kv, u1 = 0;
#pragma unroll
  for (int r = 0; r < RPW; ++r) {
    const int row = row0 + r;
    const bool live = row < rows;
    const int rl = live ? row : rows - 1;
    const int a = max(ks[rl], 0), b = min(ke[rl], n_kv);
    rs[r] = live ? a : 0;
    re[r] = live ? b : 0;
    if (live) {
      u0 = min(u0, a);
      u1 = max(u1, b);
    }
    load_row(ops[r], q, wgt, rl, lane);
    t_row[r] = FILTER ? thr[rl] : 0.f;
    cnt[r] = 0;
  }

  const int slot_lo = u0 / stride;
  const int slot_hi = (max(u1, u0) + stride - 1) / stride;
  const int tile_lo = slot_lo / kTile;
  const int tiles = max((slot_hi + kTile - 1) / kTile - tile_lo, 0);
  const int per = (tiles + splits - 1) / splits;
  const int ta = tile_lo + y * per;
  const int tb = min(ta + per, tile_lo + tiles);

  // Claim slab space for row r's staged candidates with one atomic and move them out.
  const auto flush = [&](int r) {
    const uint32_t num = cnt[r];
    uint32_t base = 0;
    if (lane == 0) base = atomicAdd(&cnt_out[row0 + r], num);
    base = __shfl(base, 0, 64);
    uint64_t* __restrict__ slab = cand + static_cast<size_t>(row0 + r) * kCandCap;
    for (uint32_t i = lane; i < num; i += 64) {
      if (base + i < static_cast<uint32_t>(kCandCap)) slab[base + i] = s_stage[r * kStage + i];
    }
    cnt[r] = 0;
  };

  if (ta < tb) {
    V8 nb0, nb1;
    float nsc;
    load_tile(nb0, nb1, nsc, kv, kscale, ta, stride, n_kv, lane);
    for (int t = ta; t < tb; ++t) {
      const V8 b0 = nb0, b1 = nb1;
      const float sc = nsc;
      // the next tile's keys are in flight while this one is scored
      load_tile(nb0, nb1, nsc, kv, kscale, min(t + 1, tb - 1), stride, n_kv, lane);

      const int slot = t * kTile + n;
      const int col = slot * stride;
      f32x16 acc[RPW];
#pragma unroll
      for (int r = 0; r < RPW; ++r) {
        const f32x16 zero = {};
        acc[r] = mfma_fp8(ops[r].qa[0], b0, zero);
      }
#pragma unroll
      for (int r = 0; r < RPW; ++r) {
        acc[r] = mfma_fp8(ops[r].qa[1], b1, acc[r]);
      }
#pragma unroll
      for (int r = 0; r < RPW; ++r) {
        const float v = lane_score<kFma>(acc[r], ops[r].w, sc, lane);
        const bool in_window = (g == 0) && (col >= rs[r]) && (col < re[r]);
        if constexpr (FILTER) {
          const bool hit = in_window && (v >= t_row[r]);
          const uint64_t mask = __ballot(hit);
          if (mask != 0) {
            const uint32_t pos = cnt[r] + static_cast<uint32_t>(__popcll(mask & ((1ull << lane) - 1ull)));
            if (hit) {
              s_stage[r * kStage + pos] =
                  (static_cast<uint64_t>(__float_as_uint(v)) << 32) | static_cast<uint32_t>(col - rs[r]);
            }
            cnt[r] += static_cast<uint32_t>(__popcll(mask));
            // room for one more tile's hits
            if (cnt[r] > static_cast<uint32_t>(kStage - kTile)) flush(r);
          }
        } else {
          if (in_window) {
            sample[static_cast<size_t>(row0 + r) * sample_stride + slot] = v;
          }
        }
      }
    }
  }

  if constexpr (FILTER) {
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
      if (cnt[r] != 0) flush(r);
    }
  }
}

// thr[row] = a score at or under the j-th largest of the row's sample scores (slots
// ceil(ks / stride) up to ceil(ke / stride)) and over every sample score below it by more
// than 2^-16 of the row's key range; -inf when the sample is too small to set one, and +inf
// for a row of at most topk keys, which then appends nothing and the select gives every key
// (repair_row) without scoring them. Zeroes cnt[row]. A sample is expected to hold
// m = topk / stride of the row's top-k; the j-th largest sample is above the k-th largest
// key only if fewer than m of the j land in the top-k, so j is `sigmas` standard
// deviations over m: j - sigmas * sqrt(j) = m.
//
// Two radix-256 rounds from the highest key bit that varies within the row: digits above
// it would put every score in one bin (and every LDS atomic on one address).
template <int kThrThreads>
__global__ __launch_bounds__(kThrThreads) void sample_threshold_kernel(
    const float* __restrict__ sample,
    int64_t sample_stride,
    const int32_t* __restrict__ ks,
    const int32_t* __restrict__ ke,
    int n_kv,
    int stride,
    int topk,
    float sigmas,
    float* __restrict__ thr,
    uint32_t* __restrict__ cnt) {
  __shared__ uint32_t s_hist[kRadix];
  __shared__ uint32_t s_scratch[kRadix / 64];
  __shared__ uint32_t s_bin, s_above, s_min, s_max;

  const int row = blockIdx.x;
  const int tx = threadIdx.x;
  if (tx == 0) cnt[row] = 0u;
  const int a = max(ks[row], 0), b = min(ke[row], n_kv);
  const int len = max(b - a, 0);
  const int j0 = (a + stride - 1) / stride;
  const int num = max((b + stride - 1) / stride - j0, 0);
  const float m = static_cast<float>(topk) * static_cast<float>(num) / static_cast<float>(max(len, 1));
  const float h = 0.5f * sigmas;
  const float root = h + sqrtf(h * h + m);
  const int j = static_cast<int>(ceilf(root * root)) + 1;
  if (len <= topk) {
    if (tx == 0) thr[row] = INFINITY;
    return;
  }
  if (j >= num) {
    if (tx == 0) thr[row] = -INFINITY;
    return;
  }
  const float* __restrict__ x = sample + static_cast<size_t>(row) * sample_stride + j0;

  if (tx == 0) {
    s_min = 0xffffffffu;
    s_max = 0u;
  }
  __syncthreads();
  uint32_t lo_key = 0xffffffffu, hi_key = 0u;
  for (int i = tx; i < num; i += kThrThreads) {
    const uint32_t key = order_key32(x[i]);
    lo_key = min(lo_key, key);
    hi_key = max(hi_key, key);
  }
  lo_key = device::warp::reduce_min<64>(lo_key);
  hi_key = device::warp::reduce_max<64>(hi_key);
  if ((tx & 63) == 0) {
    atomicMin(&s_min, lo_key);
    atomicMax(&s_max, hi_key);
  }
  __syncthreads();
  const uint32_t diff = s_min ^ s_max;
  // bits [hi, 32) are common to every key of the row
  int hi = diff == 0 ? 0 : 32 - __clz(static_cast<int>(diff));
  uint32_t prefix = hi >= 32 ? 0u : (s_max >> hi) << hi;
  uint32_t want = static_cast<uint32_t>(j);
  for (int round = 0; round < 2 && hi > 0; ++round) {
    const int lo = max(hi - 8, 0);
    const uint32_t digit_mask = (1u << (hi - lo)) - 1u;
    for (int i = tx; i < kRadix; i += kThrThreads)
      s_hist[i] = 0u;
    __syncthreads();
    for (int i = tx; i < num; i += kThrThreads) {
      const uint32_t key = order_key32(x[i]);
      if (hi >= 32 || (key >> hi) == (prefix >> hi)) {
        atomicAdd(&s_hist[(key >> lo) & digit_mask], 1u);
      }
    }
    __syncthreads();
    find_bin<kThrThreads>(s_hist, s_scratch, want, &s_bin, &s_above);
    __syncthreads();
    prefix |= s_bin << lo;
    want -= s_above;
    hi = lo;
  }
  if (tx == 0) {
    // the low edge of the bin the j-th largest is in
    // (a NaN, by its bits: the build may assume there are none)
    const float t = key32_to_float(prefix);
    thr[row] = (__float_as_uint(t) & 0x7fffffffu) > 0x7f800000u ? -INFINITY : t;
  }
}

struct SelectSmem {
  uint32_t key[kCandCap];
  uint32_t hist[kRadix];
  uint32_t scratch[kRadix / 64];
  uint32_t bin, above, cursor;
  uint32_t min_hi, max_hi;
};

// Whether the row's candidates cannot give its top-k: too few, or past the slab.
__device__ __forceinline__ bool needs_repair(uint32_t candidates, int topk) {
  return candidates < static_cast<uint32_t>(topk) || candidates > static_cast<uint32_t>(kCandCap);
}

// What a select block needs of the scoring inputs to redo a row.
struct ScoreInputs {
  const uint8_t* __restrict__ q;
  const uint8_t* __restrict__ kv;
  const float* __restrict__ kscale;
  const float* __restrict__ wgt;
  const int32_t* __restrict__ ks;
  const int32_t* __restrict__ ke;
  int n_kv;
};

// The select of candidate_topk_kernel over every key of the row's window instead of its
// candidates: each wave rescores its share of the tiles once for the key range and once per
// radix round. A row of at most topk keys gets them all, then -1.
template <int Threads, bool kFma>
__device__ __forceinline__ void
repair_row(SelectSmem& s, const ScoreInputs& in, int row, int32_t base, int32_t* __restrict__ o, int topk) {
#pragma clang fp contract(off)
  const int tx = threadIdx.x;
  const int lane = tx & 63, wave = tx >> 6;
  const int rs = max(in.ks[row], 0), re = min(in.ke[row], in.n_kv);
  const int len = max(re - rs, 0);
  if (len <= topk) {
    for (int i = tx; i < topk; i += Threads)
      o[i] = i < len ? i + base : -1;
    return;
  }

  RowOperands ops;
  load_row(ops, in.q, in.wgt, row, lane);
  // op(composite key (score key, ~position), in the window) for the keys of this wave's tiles
  const auto scan = [&](auto&& op) {
    for (int t = rs / kTile + wave; t < (re + kTile - 1) / kTile; t += Threads / 64) {
      V8 b0, b1;
      float sc;
      load_tile(b0, b1, sc, in.kv, in.kscale, t, 1, in.n_kv, lane);
      const f32x16 zero = {};
      const f32x16 acc = mfma_fp8(ops.qa[1], b1, mfma_fp8(ops.qa[0], b0, zero));
      const float v = lane_score<kFma>(acc, ops.w, sc, lane);
      const int col = t * kTile + (lane & 31);
      const uint64_t c = (static_cast<uint64_t>(order_key32(v)) << 32) | static_cast<uint32_t>(~(col - rs));
      op(c, lane < 32 && col >= rs && col < re);
    }
  };

  if (tx == 0) {
    s.cursor = 0;
    s.min_hi = 0xffffffffu;
    s.max_hi = 0u;
  }
  __syncthreads();
  uint32_t k_min = 0xffffffffu, k_max = 0u;
  scan([&](uint64_t c, bool live) {
    if (live) {
      k_min = min(k_min, static_cast<uint32_t>(c >> 32));
      k_max = max(k_max, static_cast<uint32_t>(c >> 32));
    }
  });
  k_min = device::warp::reduce_min<64>(k_min);
  k_max = device::warp::reduce_max<64>(k_max);
  if (lane == 0) {
    atomicMin(&s.min_hi, k_min);
    atomicMax(&s.max_hi, k_max);
  }
  __syncthreads();
  const uint32_t diff = s.min_hi ^ s.max_hi;
  int hi = diff == 0 ? 32 : 64 - __clz(static_cast<int>(diff));
  uint64_t prefix = hi >= 64 ? 0ull : ((static_cast<uint64_t>(s.max_hi) << 32) >> hi) << hi;
  uint32_t want = static_cast<uint32_t>(topk);
  int lo;
  for (;;) {
    lo = max(hi - 8, 0);
    const uint32_t digit_mask = (1u << (hi - lo)) - 1u;
    for (int i = tx; i < kRadix; i += Threads)
      s.hist[i] = 0u;
    __syncthreads();
    scan([&](uint64_t c, bool live) {
      if (live && (hi >= 64 || (c >> hi) == (prefix >> hi))) {
        atomicAdd(&s.hist[static_cast<uint32_t>(c >> lo) & digit_mask], 1u);
      }
    });
    __syncthreads();
    find_bin<(Threads < 256 ? Threads : 256)>(s.hist, s.scratch, want, &s.bin, &s.above);
    __syncthreads();
    const uint32_t bin = s.bin;
    prefix |= static_cast<uint64_t>(bin) << lo;
    want -= s.above;
    if (s.hist[bin] == want || lo == 0) break;
    __syncthreads();
    hi = lo;
  }
  scan([&](uint64_t c, bool live) {
    if (live && (c >> lo) >= (prefix >> lo)) {
      const uint32_t p = atomicAdd(&s.cursor, 1u);
      if (p < static_cast<uint32_t>(topk)) o[p] = static_cast<int32_t>(~static_cast<uint32_t>(c)) + base;
    }
  });
}

// out[row, 0:topk] = offsets[row] + the positions of the row's top-k candidates, by (score
// descending, position ascending); a row that needs_repair goes through repair_row.
//
// Radix-256 select of the topk largest composite keys (score key, ~position), from the
// highest bit that varies among the row's candidates down, until the candidates still in
// play are exactly the ones wanted: positions are distinct, so at bit 0 at the latest, and
// with distinct scores after two or three rounds.
template <int kSelThreads, bool kFma>
__global__ __launch_bounds__(kSelThreads) void candidate_topk_kernel(
    const uint64_t* __restrict__ cand,
    const uint32_t* __restrict__ cnt,
    const int32_t* __restrict__ offsets,
    int32_t* __restrict__ out,
    int topk,
    ScoreInputs in) {
  __shared__ SelectSmem s;
  const int row = blockIdx.x;
  const uint32_t tx = threadIdx.x;
  const int32_t base = offsets != nullptr ? offsets[row] : 0;
  int32_t* __restrict__ o = out + static_cast<size_t>(row) * topk;

  const uint32_t total = cnt[row];
  if (needs_repair(total, topk)) {
    repair_row<kSelThreads, kFma>(s, in, row, base, o, topk);
    return;
  }
  if (tx == 0) {
    s.cursor = 0;
    s.min_hi = 0xffffffffu;
    s.max_hi = 0u;
  }
  __syncthreads();
  // The score keys sit in LDS; the positions (the low word of the composite, ~position)
  // stay in the slab and are read only for the rounds under bit 32, among equal scores.
  const uint64_t* __restrict__ slab = cand + static_cast<size_t>(row) * kCandCap;
  const auto composite = [&](uint32_t i, bool low) {
    const uint32_t pos = low ? static_cast<uint32_t>(slab[i]) : 0u;
    return (static_cast<uint64_t>(s.key[i]) << 32) | static_cast<uint32_t>(~pos);
  };
  uint32_t k_min = 0xffffffffu, k_max = 0u;
  for (uint32_t i = tx; i < total; i += kSelThreads) {
    const uint32_t key = order_key32(__uint_as_float(static_cast<uint32_t>(slab[i] >> 32)));
    s.key[i] = key;
    k_min = min(k_min, key);
    k_max = max(k_max, key);
  }
  k_min = device::warp::reduce_min<64>(k_min);
  k_max = device::warp::reduce_max<64>(k_max);
  if ((tx & 63) == 0) {
    atomicMin(&s.min_hi, k_min);
    atomicMax(&s.max_hi, k_max);
  }
  __syncthreads();
  const uint32_t diff = s.min_hi ^ s.max_hi;
  // bits [hi, 64) are common to every candidate; with one score for all, the positions decide
  int hi = diff == 0 ? 32 : 64 - __clz(static_cast<int>(diff));
  uint64_t prefix = hi >= 64 ? 0ull : ((static_cast<uint64_t>(s.max_hi) << 32) >> hi) << hi;
  uint32_t want = static_cast<uint32_t>(topk);
  int lo;
  for (;;) {
    lo = max(hi - 8, 0);
    const uint32_t digit_mask = (1u << (hi - lo)) - 1u;
    for (uint32_t i = tx; i < kRadix; i += kSelThreads)
      s.hist[i] = 0u;
    __syncthreads();
    for (uint32_t i = tx; i < total; i += kSelThreads) {
      const uint64_t c = composite(i, lo < 32);
      if (hi >= 64 || (c >> hi) == (prefix >> hi)) {
        atomicAdd(&s.hist[static_cast<uint32_t>(c >> lo) & digit_mask], 1u);
      }
    }
    __syncthreads();
    find_bin<(kSelThreads < 256 ? kSelThreads : 256)>(s.hist, s.scratch, want, &s.bin, &s.above);
    __syncthreads();
    const uint32_t bin = s.bin;
    prefix |= static_cast<uint64_t>(bin) << lo;
    want -= s.above;
    if (s.hist[bin] == want || lo == 0) break;
    __syncthreads();
    hi = lo;
  }

  for (uint32_t i = tx; i < total; i += kSelThreads) {
    const uint32_t pos = static_cast<uint32_t>(slab[i]);
    const uint64_t c = (static_cast<uint64_t>(s.key[i]) << 32) | static_cast<uint32_t>(~pos);
    if ((c >> lo) >= (prefix >> lo)) {
      const uint32_t p = atomicAdd(&s.cursor, 1u);
      if (p < static_cast<uint32_t>(topk)) o[p] = static_cast<int32_t>(pos) + base;
    }
  }
}

inline auto is_fp8_e4m3fn(DLDataType dtype) -> bool {
  return dtype.lanes == 1 && dtype.bits == 8 && dtype.code == kDLFloat8_e4m3fn;
}

}  // namespace prefill_filter_topk_hip_detail

template <int RPW, bool kFma>
struct PrefillFilterTopkHip {
  static void check_inputs(
      const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView kv,
      const tvm::ffi::TensorView kscale,
      const tvm::ffi::TensorView weights,
      const tvm::ffi::TensorView ks,
      const tvm::ffi::TensorView ke) {
    using namespace host;
    using namespace prefill_filter_topk_hip_detail;
    const int64_t rows = q.size(0);
    RuntimeCheck(
        q.ndim() == 3 && q.size(1) == kHeads && q.size(2) == kDim && q.is_contiguous() && is_fp8_e4m3fn(q.dtype()),
        "q must be a dense fp8 e4m3fn [rows, 32, 128]");
    RuntimeCheck(
        kv.ndim() == 2 && kv.size(1) == kDim && kv.is_contiguous() && is_fp8_e4m3fn(kv.dtype()),
        "kv must be a dense fp8 e4m3fn [keys, 128]");
    RuntimeCheck(kv.size(0) >= 1 && kv.size(0) < (int64_t{1} << 24), "kv must hold 1 to 2^24 - 1 keys");
    RuntimeCheck(
        kscale.ndim() == 1 && kscale.size(0) == kv.size(0) && kscale.is_contiguous() && is_type<float>(kscale.dtype()),
        "kscale must be one fp32 scale per key");
    RuntimeCheck(
        weights.ndim() == 2 && weights.size(0) == rows && weights.size(1) == kHeads && weights.is_contiguous() &&
            is_type<float>(weights.dtype()),
        "weights must be a dense fp32 [rows, 32]");
    RuntimeCheck(
        ks.ndim() == 1 && ks.size(0) == rows && ks.is_contiguous() && is_type<int32_t>(ks.dtype()),
        "ks must be one int32 window start per row");
    RuntimeCheck(
        ke.ndim() == 1 && ke.size(0) == rows && ke.is_contiguous() && is_type<int32_t>(ke.dtype()),
        "ke must be one int32 window end per row");
  }

  // sample[row, j] = score of key j * stride for the row's window
  static void sample(
      const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView kv,
      const tvm::ffi::TensorView kscale,
      const tvm::ffi::TensorView weights,
      const tvm::ffi::TensorView ks,
      const tvm::ffi::TensorView ke,
      const tvm::ffi::TensorView sample,
      const int64_t stride,
      const int64_t splits) {
    using namespace host;
    using namespace prefill_filter_topk_hip_detail;
    check_inputs(q, kv, kscale, weights, ks, ke);
    const int64_t rows = q.size(0), n_kv = kv.size(0);
    RuntimeCheck(stride >= 1 && splits >= 1, "stride and splits must be positive");
    // the last tile is written whole
    RuntimeCheck(
        sample.ndim() == 2 && sample.size(0) == rows && sample.stride(1) == 1 && is_type<float>(sample.dtype()) &&
            sample.size(1) >= ((n_kv + stride - 1) / stride + kTile - 1) / kTile * kTile,
        "sample must be fp32 [rows, at least the slots of whole tiles]");
    if (rows == 0) return;
    LaunchKernel(static_cast<uint32_t>((rows + RPW - 1) / RPW * splits), 64, q.device())(
        score_kernel<RPW, false, kFma>,
        static_cast<const uint8_t*>(q.data_ptr()),
        static_cast<const uint8_t*>(kv.data_ptr()),
        static_cast<const float*>(kscale.data_ptr()),
        static_cast<const float*>(weights.data_ptr()),
        static_cast<const int32_t*>(ks.data_ptr()),
        static_cast<const int32_t*>(ke.data_ptr()),
        static_cast<int>(rows),
        static_cast<int>(n_kv),
        static_cast<int>(stride),
        static_cast<float*>(sample.data_ptr()),
        sample.stride(0),
        static_cast<const float*>(nullptr),
        static_cast<uint64_t*>(nullptr),
        static_cast<uint32_t*>(nullptr),
        static_cast<int>(splits));
  }

  // cand[row, :] / cnt[row] = the row's (position, score) pairs at or over thr[row]; cnt
  // must come in zeroed (threshold does it)
  static void filter(
      const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView kv,
      const tvm::ffi::TensorView kscale,
      const tvm::ffi::TensorView weights,
      const tvm::ffi::TensorView ks,
      const tvm::ffi::TensorView ke,
      const tvm::ffi::TensorView thr,
      const tvm::ffi::TensorView cand,
      const tvm::ffi::TensorView cnt,
      const int64_t splits) {
    using namespace host;
    using namespace prefill_filter_topk_hip_detail;
    check_inputs(q, kv, kscale, weights, ks, ke);
    const int64_t rows = q.size(0);
    RuntimeCheck(
        thr.ndim() == 1 && thr.size(0) == rows && thr.is_contiguous() && is_type<float>(thr.dtype()),
        "thr must be one fp32 threshold per row");
    RuntimeCheck(
        cand.ndim() == 2 && cand.size(0) == rows && cand.size(1) == kCandCap && cand.is_contiguous() &&
            is_type<int64_t>(cand.dtype()),
        "cand must be a dense int64 [rows, 8192]");
    RuntimeCheck(
        cnt.ndim() == 1 && cnt.size(0) == rows && cnt.is_contiguous() && is_type<int32_t>(cnt.dtype()),
        "cnt must be one int32 count per row");
    RuntimeCheck(splits >= 1, "splits must be positive");
    if (rows == 0) return;
    LaunchKernel(static_cast<uint32_t>((rows + RPW - 1) / RPW * splits), 64, q.device())(
        score_kernel<RPW, true, kFma>,
        static_cast<const uint8_t*>(q.data_ptr()),
        static_cast<const uint8_t*>(kv.data_ptr()),
        static_cast<const float*>(kscale.data_ptr()),
        static_cast<const float*>(weights.data_ptr()),
        static_cast<const int32_t*>(ks.data_ptr()),
        static_cast<const int32_t*>(ke.data_ptr()),
        static_cast<int>(rows),
        static_cast<int>(kv.size(0)),
        1,
        static_cast<float*>(nullptr),
        int64_t{0},
        static_cast<const float*>(thr.data_ptr()),
        static_cast<uint64_t*>(cand.data_ptr()),
        static_cast<uint32_t*>(cnt.data_ptr()),
        static_cast<int>(splits));
  }
};

template <int THR, int SEL, bool kFma>
struct PrefillFilterTopkSelectHip {
  static void threshold(
      const tvm::ffi::TensorView sample,
      const tvm::ffi::TensorView ks,
      const tvm::ffi::TensorView ke,
      const tvm::ffi::TensorView thr,
      const tvm::ffi::TensorView cnt,
      const int64_t n_kv,
      const int64_t stride,
      const int64_t topk,
      const double sigmas) {
    using namespace host;
    using namespace prefill_filter_topk_hip_detail;
    const int64_t rows = thr.size(0);
    RuntimeCheck(
        sample.ndim() == 2 && sample.size(0) == rows && sample.stride(1) == 1 && is_type<float>(sample.dtype()),
        "sample must be one fp32 row per row");
    RuntimeCheck(sample.size(1) >= (n_kv + stride - 1) / stride, "sample must cover every slot");
    RuntimeCheck(
        ks.size(0) == rows && ke.size(0) == rows && is_type<int32_t>(ks.dtype()) && is_type<int32_t>(ke.dtype()),
        "ks / ke must be one int32 window per row");
    RuntimeCheck(
        cnt.ndim() == 1 && cnt.size(0) == rows && cnt.is_contiguous() && is_type<int32_t>(cnt.dtype()),
        "cnt must be one int32 count per row");
    RuntimeCheck(stride >= 1 && topk >= 1, "stride and topk must be positive");
    if (rows == 0) return;
    LaunchKernel(static_cast<uint32_t>(rows), THR, thr.device())(
        sample_threshold_kernel<THR>,
        static_cast<const float*>(sample.data_ptr()),
        sample.stride(0),
        static_cast<const int32_t*>(ks.data_ptr()),
        static_cast<const int32_t*>(ke.data_ptr()),
        static_cast<int>(n_kv),
        static_cast<int>(stride),
        static_cast<int>(topk),
        static_cast<float>(sigmas),
        static_cast<float*>(thr.data_ptr()),
        static_cast<uint32_t*>(cnt.data_ptr()));
  }

  static void select(
      const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView kv,
      const tvm::ffi::TensorView kscale,
      const tvm::ffi::TensorView weights,
      const tvm::ffi::TensorView ks,
      const tvm::ffi::TensorView ke,
      const tvm::ffi::TensorView cand,
      const tvm::ffi::TensorView cnt,
      const tvm::ffi::Optional<tvm::ffi::TensorView> offsets,
      const tvm::ffi::TensorView out) {
    using namespace host;
    using namespace prefill_filter_topk_hip_detail;
    PrefillFilterTopkHip<1, kFma>::check_inputs(q, kv, kscale, weights, ks, ke);
    const int64_t rows = q.size(0);
    RuntimeCheck(
        cand.ndim() == 2 && cand.size(0) == rows && cand.size(1) == kCandCap && cand.is_contiguous() &&
            is_type<int64_t>(cand.dtype()),
        "cand must be a dense int64 [rows, 8192]");
    RuntimeCheck(
        cnt.ndim() == 1 && cnt.size(0) == rows && cnt.is_contiguous() && is_type<int32_t>(cnt.dtype()),
        "cnt must be one int32 count per row");
    RuntimeCheck(
        out.ndim() == 2 && out.size(0) == rows && out.is_contiguous() && out.size(1) >= 1 && out.size(1) <= kCandCap &&
            is_type<int32_t>(out.dtype()),
        "out must be a dense int32 [rows, topk]");
    const int32_t* offsets_ptr = nullptr;
    if (offsets.has_value()) {
      RuntimeCheck(
          offsets.value().size(0) >= rows && offsets.value().is_contiguous() &&
              is_type<int32_t>(offsets.value().dtype()),
          "offsets must be one int32 output offset per row");
      offsets_ptr = static_cast<const int32_t*>(offsets.value().data_ptr());
    }
    if (rows == 0) return;
    LaunchKernel(static_cast<uint32_t>(rows), SEL, out.device())(
        candidate_topk_kernel<SEL, kFma>,
        static_cast<const uint64_t*>(cand.data_ptr()),
        static_cast<const uint32_t*>(cnt.data_ptr()),
        offsets_ptr,
        static_cast<int32_t*>(out.data_ptr()),
        static_cast<int>(out.size(1)),
        ScoreInputs{
            static_cast<const uint8_t*>(q.data_ptr()),
            static_cast<const uint8_t*>(kv.data_ptr()),
            static_cast<const float*>(kscale.data_ptr()),
            static_cast<const float*>(weights.data_ptr()),
            static_cast<const int32_t*>(ks.data_ptr()),
            static_cast<const int32_t*>(ke.data_ptr()),
            static_cast<int>(kv.size(0))});
  }
};

}  // namespace sglang
