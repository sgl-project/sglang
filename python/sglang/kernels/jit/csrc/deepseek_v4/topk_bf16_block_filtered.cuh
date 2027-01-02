/**
 * \brief Coalesced 128-bit block-max (`amax8` / `amax16`), exact 2-stage block-filtered BF16 top-k,
 *        and fused L20 token top-k + candidate-block select/sort kernels for DeepSeek-V4.1 Indexer.
 *
 * 1. amax_bf16_128b_kernel<kUsePDL, kBlockTokens>:
 *    Unit-stride 128-bit (8x BF16) coalesced HBM read pass computing per-8-token (zero shuffles) or
 *    per-16-token (single xor-1 warp shuffle) block maxima with zero shared-memory atomics.
 *
 * 2. topk_bf16_block_filtered_kernel<kUsePDL, kBlockSize, kOccupancy>:
 *    Exact 2-stage BF16 top-k + page-table transform over amax16 (for dense c=2 layers 16k < L <= 128k).
 *    Phase 1 selects exact top-k blocks from amax16 (16x fewer elements/atomics than full logits);
 *    Phase 2 gathers only those k * 16 tokens for exact token top-k.
 *
 * 3. topk_and_publish_from_amax8_kernel<kUsePDL, kBlockSize, kOccupancy>:
 *    Single-CTA fused L20 kernel reading amax8 once and sharing Pass 1 MSB histogram between:
 *      (a) exact token top-k (k <= 1024) via block-filtered gather of k * 8 tokens, and
 *      (b) exact candidate-block top-k (topk_blocks <= 2048, newest block forced to +inf)
 *          + ascending bitmap sort + physical-block page-table transform + valid_lens.
 *    Supports 16k < L <= 128k (512t) and 128k < L <= 256k (1024t) without folding.
 *
 * 4. select_and_sort_candidate_blocks_kernel:
 *    Identity shortcut (amax8 = nullptr) for L <= 16k (nblocks <= topk_blocks).
 */
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <bit>
#include <cstdint>
#include <limits>

namespace sglang {

namespace device::bf16_block_topk {

inline constexpr uint32_t kVecSize = 8u;
inline constexpr uint32_t kMaxVecs = 4u;
inline constexpr uint32_t kElemsPerThread = kVecSize * kMaxVecs;
inline constexpr uint32_t kMaxTopK = 2048u;
inline constexpr uint32_t kNumBins = 256u;
inline constexpr uint32_t kSinkBin = kNumBins;
inline constexpr uint32_t kNegShift = 16u;
inline constexpr uint32_t kHistStride = kNumBins + kNegShift + 4u;  // keeps both rows 16 B aligned
inline constexpr uint32_t kPadElem = 0xFFFFu;
inline constexpr uint32_t kNegZeroBits = 0x8000u;
inline constexpr uint16_t kPosInfBits = 0x7F80u;
inline constexpr uint16_t kNegInfBits = 0xFF80u;
inline constexpr int32_t kBlockPad = std::numeric_limits<int32_t>::max();

using vec_t = device::AlignedVector<bf16x2_t, kVecSize / 2u>;
static_assert(kHistStride % 4u == 0u);
static_assert(kElemsPerThread == 32u);

template <typename To, typename From>
SGL_DEVICE To bitcast(From const f) {
  static_assert(sizeof(From) == sizeof(To));
  return reinterpret_cast<To const&>(f);
}

SGL_DEVICE uint32_t warp_exclusive_suffix_sum(uint32_t const x, uint32_t const lane_id) {
  uint32_t inc = x;
#pragma unroll
  for (uint32_t offset = 1u; offset < device::kWarpThreads; offset <<= 1u) {
    uint32_t const t = __shfl_down_sync(device::warp::kFullMask, inc, static_cast<int32_t>(offset));
    if (lane_id + offset < device::kWarpThreads) inc += t;
  }
  return inc - x;
}

struct Pivot {
  uint32_t bin;
  uint32_t remain;
};

SGL_DEVICE void find_pivot_warp(
    uint32_t const* const hist,
    uint32_t const k,
    bool const msb_mode,
    bool const negative,
    uint32_t const lane_id,
    uint32_t& out_bin,
    uint32_t& out_remain) {
  bool const reverse = msb_mode ? (lane_id < 16u) : negative;
  uint32_t raw_base = reverse ? (0xF8u - 8u * lane_id) : (8u * lane_id - (msb_mode ? 0x80u : 0u));
  if (msb_mode && reverse) raw_base += kNegShift;
  device::AlignedVector<uint32_t, 4> lo, hi;
  lo.load(hist + raw_base);
  hi.load(hist + raw_base + 4u);
  uint32_t count[8];
#pragma unroll
  for (uint32_t i = 0u; i < 8u; ++i) {
    uint32_t const fwd = (i < 4u) ? lo[i] : hi[i - 4u];
    uint32_t const rev = (i < 4u) ? hi[3u - i] : lo[7u - i];
    count[i] = reverse ? rev : fwd;
  }
  uint32_t local = 0u;
#pragma unroll
  for (uint32_t i = 0u; i < 8u; ++i) {
    local += count[i];
  }
  uint32_t suffix[9];
  suffix[8] = warp_exclusive_suffix_sum(local, lane_id);
#pragma unroll
  for (int32_t j = 7; j >= 0; --j) {
    suffix[j] = suffix[j + 1] + count[j];
  }
  bool const found = suffix[8] < k && k <= suffix[0];
  uint32_t offset = 0u;
  uint32_t next = suffix[1];
#pragma unroll
  for (uint32_t j = 1u; j < 8u; ++j) {
    if (suffix[j] >= k) {
      offset = j;
      next = suffix[j + 1u];
    }
  }
  if (found) {
    out_bin = 8u * lane_id + offset;
    out_remain = k - next;
  }
}

SGL_DEVICE uint32_t pack_hits(uint32_t const (&m)[4]) {
  uint32_t const lo = __byte_perm(m[0], m[1], 0x7531u);
  uint32_t const hi = __byte_perm(m[2], m[3], 0x7531u);
  int32_t const nib = __dp4a(static_cast<int32_t>(lo), static_cast<int32_t>(0xF8FCFEFFu), 0);
  return static_cast<uint32_t>(__dp4a(static_cast<int32_t>(hi), static_cast<int32_t>(0x80C0E0F0u), nib));
}

SGL_DEVICE bf16_t reduce_vec_max(vec_t const& v) {
  bf16x2_t const m01 = __hmax2(v[0], v[1]);
  bf16x2_t const m23 = __hmax2(v[2], v[3]);
  bf16x2_t const m = __hmax2(m01, m23);
  return __hmax(__low2bfloat16(m), __high2bfloat16(m));
}

template <uint32_t kBlockSize>
SGL_DEVICE void zero_hist_row(uint32_t (&row)[kHistStride], uint32_t const tx) {
  using zero_vec_t = device::AlignedVector<uint32_t, 4>;
  static_assert(sizeof(row) % sizeof(zero_vec_t) == 0u);
  constexpr uint32_t kZeroVecs = sizeof(row) / sizeof(zero_vec_t);
  zero_vec_t zeros;
  zeros.fill(0u);
#pragma unroll
  for (uint32_t idx = tx; idx < kZeroVecs; idx += kBlockSize) {
    zeros.store(row, idx);
  }
}

template <uint32_t kBlockSize>
SGL_DEVICE void zero_histograms(uint32_t (&histogram)[2][kHistStride], uint32_t const tx) {
  using zero_vec_t = device::AlignedVector<uint32_t, 4>;
  static_assert(sizeof(histogram) % sizeof(zero_vec_t) == 0u);
  constexpr uint32_t kZeroVecs = sizeof(histogram) / sizeof(zero_vec_t);
  zero_vec_t zeros;
  zeros.fill(0u);
#pragma unroll
  for (uint32_t idx = tx; idx < kZeroVecs; idx += kBlockSize) {
    zeros.store(histogram, idx);
  }
}

// Run Pass 1 (optional, skipped when `kBuildMsb == false` and histogram[0] is already populated) + Pass 2 + census.
template <uint32_t kBlockSize, uint32_t kMaxLocalVecs, bool kBuildMsb = true>
SGL_DEVICE void radix_select_register_vecs(
    vec_t const (&vecs)[kMaxLocalVecs],
    uint32_t const num_my,
    uint32_t const topk,
    uint32_t const tx,
    uint32_t const warp_id,
    uint32_t const lane_id,
    uint32_t (&histogram)[2][kHistStride],
    uint32_t& count_gt_eq,
    uint32_t& pivot_bin_smem,
    uint32_t& pivot_remain_smem,
    uint32_t& out_hits,
    uint32_t& out_stage_off,
    uint32_t& out_eq_total) {
  if (tx == 0u) count_gt_eq = 0u;

  uint32_t* const hist_msb = histogram[0];
  if constexpr (kBuildMsb) {
#pragma unroll
    for (uint32_t i = 0u; i < kMaxLocalVecs; ++i) {
      if (i >= num_my) break;
#pragma unroll
      for (uint32_t j = 0u; j < kVecSize / 2u; ++j) {
        uint32_t const raw = bitcast<uint32_t>(vecs[i][j]);
        uint32_t const b0 = __byte_perm(raw, 0u, 0x4441u);
        uint32_t const b1 = __byte_perm(raw, 0u, 0x4443u);
        atomicAdd(hist_msb + b0 + (b0 >> 7u) * kNegShift, 1u);
        atomicAdd(hist_msb + b1 + (b1 >> 7u) * kNegShift, 1u);
      }
    }
    __syncthreads();
  }

  auto const pivot_of =
      [&](uint32_t const* const hist, uint32_t const k, bool const msb_mode, bool const neg) -> Pivot {
    if (warp_id == 0u) find_pivot_warp(hist, k, msb_mode, neg, lane_id, pivot_bin_smem, pivot_remain_smem);
    __syncthreads();
    return {pivot_bin_smem, pivot_remain_smem};
  };

  Pivot const msb = pivot_of(hist_msb, topk, true, false);
  bool const negative = msb.bin < 0x80u;
  uint32_t const pivot_hi = negative ? (0xFFu - msb.bin) : (msb.bin - 0x80u);

  uint32_t* const hist_lsb = histogram[1];
  bf16x2_t const pivot_hi_x2 = bitcast<bf16x2_t>((pivot_hi << 16u) | pivot_hi);
  constexpr uint32_t kSinkBinX2 = (kSinkBin << 16u) | kSinkBin;
#pragma unroll
  for (uint32_t i = 0u; i < kMaxLocalVecs; ++i) {
    if (i >= num_my) break;
#pragma unroll
    for (uint32_t j = 0u; j < kVecSize / 2u; ++j) {
      uint32_t const raw = bitcast<uint32_t>(vecs[i][j]);
      uint32_t const hi = __byte_perm(raw, 0u, 0x5341u);
      uint32_t const sel = __heq2_mask(bitcast<bf16x2_t>(hi), pivot_hi_x2);
      uint32_t const lo = raw & 0x00FF00FFu;
      uint32_t const bins = (sel & lo) | (~sel & kSinkBinX2);
      atomicAdd(hist_lsb + __byte_perm(bins, 0u, 0x4410u), 1u);
      atomicAdd(hist_lsb + __byte_perm(bins, 0u, 0x4432u), 1u);
    }
  }
  __syncthreads();

  Pivot const lsb = pivot_of(hist_lsb, msb.remain, false, negative);
  uint32_t const pivot_lo = negative ? (0xFFu - lsb.bin) : lsb.bin;
  uint32_t const pivot_bits = (pivot_hi << 8u) | pivot_lo;
  bf16x2_t const pivot_x2 = bitcast<bf16x2_t>((pivot_bits << 16u) | pivot_bits);

  uint32_t gt_mask = 0u;
  uint32_t eq_mask = 0u;
  constexpr uint32_t kInsert[4] = {0x3214u, 0x3240u, 0x3410u, 0x4210u};
#pragma unroll
  for (uint32_t i = 0u; i < kMaxLocalVecs; ++i) {
    if (i >= num_my) break;
    uint32_t gt[4], eq[4];
#pragma unroll
    for (uint32_t j = 0u; j < kVecSize / 2u; ++j) {
      gt[j] = __hgt2_mask(vecs[i][j], pivot_x2);
      eq[j] = __heq2_mask(vecs[i][j], pivot_x2);
    }
    gt_mask = __byte_perm(gt_mask, pack_hits(gt), kInsert[i]);
    eq_mask = __byte_perm(eq_mask, pack_hits(eq), kInsert[i]);
  }
  uint32_t const cnt_gt = __popc(gt_mask);
  uint32_t const cnt_eq = __popc(eq_mask);

  uint32_t const local = (cnt_gt << 16u) | cnt_eq;
  uint32_t const warp_inc = device::warp::inclusive_sum(local, lane_id);
  uint32_t warp_base = 0u;
  if (lane_id == device::kWarpThreads - 1u) warp_base = atomicAdd(&count_gt_eq, warp_inc);
  warp_base = __shfl_sync(device::warp::kFullMask, warp_base, static_cast<int32_t>(device::kWarpThreads - 1u));
  uint32_t const before = warp_base + warp_inc - local;

  uint32_t eq_total = lsb.remain;
  if (pivot_bits == kNegZeroBits) {
    __syncthreads();
    eq_total = topk - (count_gt_eq >> 16u);
  }
  uint32_t const gt_before = before >> 16u;
  uint32_t const eq_before = before & 0xFFFFu;
  uint32_t const eq_start = min(eq_before, eq_total);
  uint32_t const eq_quota = min(eq_before + cnt_eq, eq_total) - eq_start;
  if (eq_quota == 0u) {
    eq_mask = 0u;
  } else {
#pragma unroll 1
    for (uint32_t n = cnt_eq; n > eq_quota; --n) {
      eq_mask &= eq_mask - 1u;
    }
  }
  out_hits = gt_mask | eq_mask;
  out_stage_off = gt_before + eq_start;
  out_eq_total = eq_total;
}

// ---------------------------------------------------------------------------
// Kernel 1: Unit-stride 128-bit coalesced amax8 / amax16 reduction (zero atomics).
// ---------------------------------------------------------------------------

struct AmaxParams {
  bf16_t const* __restrict__ scores;
  int32_t const* __restrict__ seq_lens;
  bf16_t* __restrict__ amax_out;
  int64_t score_stride;
  int64_t amax_stride;
  uint32_t max_blocks;
};

template <bool kUsePDL, uint32_t kBlockTokens>
__global__ __launch_bounds__(256, 4) void amax_bf16_128b_kernel(__grid_constant__ AmaxParams const params) {
  static_assert(kBlockTokens == 8u || kBlockTokens == 16u);
  constexpr uint32_t kThreads = 256u;
  constexpr uint32_t kUnroll = 4u;
  constexpr uint32_t kVecsPerCTA = kThreads * kUnroll;  // 1024 vectors = 8192 tokens/CTA
  uint32_t const bx = blockIdx.y;
  uint32_t const tx = threadIdx.x;
  uint32_t const lane_id = tx & 31u;
  uint32_t const warp_id = tx >> 5u;

  uint32_t const seq_len = static_cast<uint32_t>(params.seq_lens[bx]);
  uint32_t const num_vecs = (seq_len + 7u) >> 3u;
  uint32_t const vec_base = blockIdx.x * kVecsPerCTA;
  if (vec_base >= num_vecs) return;

  device::PDLWaitPrimary<kUsePDL>();

  bf16_t const* __restrict__ const scores_row = params.scores + static_cast<int64_t>(bx) * params.score_stride;
  uint16_t* __restrict__ const amax_row =
      reinterpret_cast<uint16_t*>(params.amax_out + static_cast<int64_t>(bx) * params.amax_stride);
  uint32_t const num_full = seq_len >> 3u;
  uint32_t const nblocks = (seq_len + kBlockTokens - 1u) / kBlockTokens;

#pragma unroll
  for (uint32_t u = 0u; u < kUnroll; ++u) {
    uint32_t const v = vec_base + u * kThreads + tx;
    bf16_t mx = bitcast<bf16_t>(kNegInfBits);
    if (v < num_full) {
      vec_t vec;
      vec.load(scores_row, v);
      mx = reduce_vec_max(vec);
    } else if (v < num_vecs) {
      uint16_t const* const ptr = reinterpret_cast<uint16_t const*>(scores_row) + v * kVecSize;
      uint32_t const n = seq_len - v * kVecSize;
      vec_t vec;
#pragma unroll
      for (uint32_t j = 0u; j < kVecSize / 2u; ++j) {
        vec[j].x = bitcast<bf16_t>((2u * j + 0u < n) ? ptr[2u * j + 0u] : kNegInfBits);
        vec[j].y = bitcast<bf16_t>((2u * j + 1u < n) ? ptr[2u * j + 1u] : kNegInfBits);
      }
      mx = reduce_vec_max(vec);
    }

    if constexpr (kBlockTokens == 8u) {
      if (v < nblocks) {
        amax_row[v] = bitcast<uint16_t>(mx);
      }
    } else {
      uint32_t const my_bits = static_cast<uint32_t>(bitcast<uint16_t>(mx));
      uint32_t const peer_bits = __shfl_xor_sync(device::warp::kFullMask, my_bits, 1);
      bf16_t const pair_mx = __hmax(mx, bitcast<bf16_t>(static_cast<uint16_t>(peer_bits)));
      // Compact even lanes (0, 2, ..., 30) into lanes 0..15 for one contiguous 32B coalesced store per warp.
      uint32_t const out_bits = __shfl_sync(
          device::warp::kFullMask,
          static_cast<uint32_t>(bitcast<uint16_t>(pair_mx)),
          static_cast<int32_t>((lane_id & 15u) * 2u));
      uint32_t const blk = ((vec_base + u * kThreads) >> 1u) + warp_id * 16u + lane_id;
      if (lane_id < 16u && blk < nblocks) {
        amax_row[blk] = static_cast<uint16_t>(out_bits);
      }
    }
  }

  device::PDLTriggerSecondary<kUsePDL>();
}

// ---------------------------------------------------------------------------
// Kernel 2: Exact 2-stage block-filtered BF16 Top-K over amax16 (dense c=2, 16k < L <= 128k).
// 256 threads, occupancy 4 (64 regs/thread -> STACK:0, 1024 threads/SM).
// ---------------------------------------------------------------------------

struct BlockFilteredParams {
  bf16_t const* __restrict__ scores;
  bf16_t const* __restrict__ amax;
  int32_t const* __restrict__ seq_lens;
  int32_t const* __restrict__ page_table;
  int32_t* __restrict__ page_indices;
  int64_t score_stride;
  int64_t amax_stride;
  int64_t page_table_stride;
  int64_t page_indices_stride;
  uint32_t topk;
  uint32_t page_bits;
};

struct BlockFilteredSmem {
  uint32_t count_gt_eq;
  uint32_t pivot_bin;
  uint32_t pivot_remain;
  alignas(16) uint32_t histogram[2][kHistStride];
  alignas(16) uint32_t stage[kMaxTopK];
};

template <bool kUsePDL, uint32_t kBlockSize, uint32_t kOccupancy>
__global__ __launch_bounds__(kBlockSize, kOccupancy) void topk_bf16_block_filtered_16_kernel(
    __grid_constant__ BlockFilteredParams const params) {
  static_assert(kBlockSize == 256u || kBlockSize == 512u);

  __shared__ BlockFilteredSmem smem;

  uint32_t const bx = blockIdx.x;
  uint32_t const tx = threadIdx.x;
  uint32_t const lane_id = device::warp::get_lane_id();
  uint32_t const warp_id = tx / device::kWarpThreads;
  uint32_t const topk = params.topk;
  int32_t const* __restrict__ const table = params.page_table + static_cast<int64_t>(bx) * params.page_table_stride;
  int32_t* __restrict__ const out = params.page_indices + static_cast<int64_t>(bx) * params.page_indices_stride;
  uint32_t const page_bits = params.page_bits;
  uint32_t const page_mask = (1u << page_bits) - 1u;

  auto const transform = [&](uint32_t const idx) -> int32_t {
    return (table[idx >> page_bits] << page_bits) | static_cast<int32_t>(idx & page_mask);
  };

  zero_histograms<kBlockSize>(smem.histogram, tx);

  uint32_t const seq_len = static_cast<uint32_t>(params.seq_lens[bx]);
  device::PDLWaitPrimary<kUsePDL>();

  if (seq_len <= topk) {
    for (uint32_t t = tx; t < topk; t += kBlockSize) {
      out[t] = (t < seq_len) ? transform(t) : -1;
    }
    return device::PDLTriggerSecondary<kUsePDL>();
  }

  bf16_t const* __restrict__ const scores_row = params.scores + static_cast<int64_t>(bx) * params.score_stride;
  bf16_t const* __restrict__ const amax_row = params.amax + static_cast<int64_t>(bx) * params.amax_stride;

  uint32_t const num_blocks = (seq_len + 15u) >> 4u;
  uint32_t num_sel_blocks = 0u;

  if (num_blocks <= topk) {
    for (uint32_t b = tx; b < num_blocks; b += kBlockSize) {
      smem.stage[b] = b;
    }
    num_sel_blocks = num_blocks;
    __syncthreads();
  } else {
    uint32_t const num_vecs = (num_blocks + kVecSize - 1u) / kVecSize;
    uint32_t const num_full = num_blocks / kVecSize;
    uint32_t const vecs_per_thread = num_vecs / kBlockSize;
    uint32_t const vecs_rem = num_vecs % kBlockSize;
    uint32_t const vec_start = tx * vecs_per_thread + min(tx, vecs_rem);
    uint32_t const num_my = vecs_per_thread + (tx < vecs_rem ? 1u : 0u);

    vec_t vecs[kMaxVecs];
#pragma unroll
    for (uint32_t i = 0u; i < kMaxVecs; ++i) {
      if (i >= num_my) break;
      uint32_t const v = vec_start + i;
      if (v < num_full) {
        vecs[i].load(amax_row, v);
      } else {
        uint16_t const* const ptr = reinterpret_cast<uint16_t const*>(amax_row) + v * kVecSize;
        uint32_t const n = num_blocks - v * kVecSize;
#pragma unroll
        for (uint32_t j = 0u; j < kVecSize / 2u; ++j) {
          vecs[i][j].x = bitcast<bf16_t>((2u * j + 0u < n) ? ptr[2u * j + 0u] : static_cast<uint16_t>(kPadElem));
          vecs[i][j].y = bitcast<bf16_t>((2u * j + 1u < n) ? ptr[2u * j + 1u] : static_cast<uint16_t>(kPadElem));
        }
      }
    }

    __syncthreads();

    uint32_t hits = 0u;
    uint32_t stage_off = 0u;
    uint32_t eq_total = 0u;
    radix_select_register_vecs<kBlockSize, kMaxVecs>(
        vecs,
        num_my,
        topk,
        tx,
        warp_id,
        lane_id,
        smem.histogram,
        smem.count_gt_eq,
        smem.pivot_bin,
        smem.pivot_remain,
        hits,
        stage_off,
        eq_total);

    uint32_t* dst = smem.stage + stage_off;
    uint32_t const elem_base = vec_start * kVecSize;
    while (hits != 0u) {
      uint32_t const e = static_cast<uint32_t>(__ffs(static_cast<int32_t>(hits))) - 1u;
      hits &= hits - 1u;
      *dst++ = elem_base + e;
    }
    __syncthreads();
    uint32_t const totals = smem.count_gt_eq;
    num_sel_blocks = (totals >> 16u) + min(totals & 0xFFFFu, eq_total);
    zero_histograms<kBlockSize>(smem.histogram, tx);
  }

  // Phase 2: pair adjacent lanes (2t, 2t+1) to load both 16B halves of each 32B block sector.
  vec_t tok_vecs[kMaxVecs];
  uint32_t tok_bases[kMaxVecs];
  uint32_t num_my_tok = 0u;
  uint32_t const pair_idx = tx >> 1u;
  uint32_t const half = tx & 1u;
#pragma unroll
  for (uint32_t i = 0u; i < kMaxVecs; ++i) {
    uint32_t const slot = pair_idx + i * (kBlockSize / 2u);
    if (slot >= num_sel_blocks) break;
    uint32_t const blk_id = smem.stage[slot];
    uint32_t const vec_idx = blk_id * 2u + half;
    uint32_t const tok_base = vec_idx * 8u;
    tok_bases[i] = tok_base;
    if (tok_base + 8u <= seq_len) {
      tok_vecs[i].load(scores_row, vec_idx);
    } else if (tok_base < seq_len) {
      uint16_t const* const ptr = reinterpret_cast<uint16_t const*>(scores_row) + tok_base;
      uint32_t const n = seq_len - tok_base;
#pragma unroll
      for (uint32_t j = 0u; j < kVecSize / 2u; ++j) {
        tok_vecs[i][j].x = bitcast<bf16_t>((2u * j + 0u < n) ? ptr[2u * j + 0u] : static_cast<uint16_t>(kPadElem));
        tok_vecs[i][j].y = bitcast<bf16_t>((2u * j + 1u < n) ? ptr[2u * j + 1u] : static_cast<uint16_t>(kPadElem));
      }
    } else {
      bf16_t const pad = bitcast<bf16_t>(static_cast<uint16_t>(kPadElem));
#pragma unroll
      for (uint32_t j = 0u; j < kVecSize / 2u; ++j) {
        tok_vecs[i][j].x = pad;
        tok_vecs[i][j].y = pad;
      }
    }
    num_my_tok = i + 1u;
  }

  __syncthreads();

  uint32_t hits = 0u;
  uint32_t stage_off = 0u;
  uint32_t eq_total = 0u;
  radix_select_register_vecs<kBlockSize, kMaxVecs>(
      tok_vecs,
      num_my_tok,
      topk,
      tx,
      warp_id,
      lane_id,
      smem.histogram,
      smem.count_gt_eq,
      smem.pivot_bin,
      smem.pivot_remain,
      hits,
      stage_off,
      eq_total);

  uint32_t* dst = smem.stage + stage_off;
#pragma unroll
  for (uint32_t i = 0u; i < kMaxVecs; ++i) {
    uint32_t byte_hits = (hits >> (8u * i)) & 0xFFu;
    uint32_t const base = tok_bases[i];
    while (byte_hits != 0u) {
      uint32_t const e = static_cast<uint32_t>(__ffs(static_cast<int32_t>(byte_hits))) - 1u;
      byte_hits &= byte_hits - 1u;
      *dst++ = base + e;
    }
  }

  device::PDLTriggerSecondary<kUsePDL>();
  __syncthreads();

  uint32_t const totals = smem.count_gt_eq;
  uint32_t const num_staged = (totals >> 16u) + min(totals & 0xFFFFu, eq_total);
  for (uint32_t t = tx; t < topk; t += kBlockSize) {
    out[t] = (t < num_staged) ? transform(smem.stage[t]) : -1;
  }
}

// ---------------------------------------------------------------------------
// Kernel 3: Fused L20 Token Top-K + Candidate-Block Publish directly from amax8.
// Reads amax8 once, shares Pass 1 MSB histogram for both token top-k and block top-k,
// gathers only topk * 8 tokens from scores (no folding even at 256k!).
// ---------------------------------------------------------------------------

struct FusedL20FromAmax8Params {
  bf16_t const* __restrict__ scores;
  bf16_t const* __restrict__ amax8;
  int32_t const* __restrict__ seq_lens;
  int32_t const* __restrict__ page_table;
  int32_t* __restrict__ page_indices;
  int32_t* __restrict__ out_blocks;
  int32_t* __restrict__ out_phys_blocks;
  int32_t* __restrict__ out_valid_lens;
  int64_t score_stride;
  int64_t amax8_stride;
  int64_t page_table_stride;
  int64_t page_indices_stride;
  int64_t blocks_stride;
  int64_t phys_stride;
  uint32_t topk;
  uint32_t topk_blocks;
  uint32_t page_bits;
  uint32_t bpp_bits;
};

template <uint32_t kBlockSize>
struct FusedL20Smem {
  uint32_t count_gt_eq;
  uint32_t pivot_bin;
  uint32_t pivot_remain;
  uint32_t warp_sum[device::kWarpThreads];
  alignas(16) uint32_t histogram[2][kHistStride];
  alignas(16) uint32_t stage[kMaxTopK];
  alignas(16) uint32_t bitmap[kBlockSize];
};

template <bool kUsePDL, uint32_t kBlockSize, uint32_t kOccupancy>
__global__ __launch_bounds__(kBlockSize, kOccupancy) void topk_and_publish_from_amax8_kernel(
    __grid_constant__ FusedL20FromAmax8Params const params) {
  static_assert(kBlockSize == 512u || kBlockSize == 1024u);
  constexpr uint32_t kNumWarps = kBlockSize / device::kWarpThreads;
  static_assert(kNumWarps <= device::kWarpThreads);

  __shared__ FusedL20Smem<kBlockSize> smem;

  uint32_t const bx = blockIdx.x;
  uint32_t const tx = threadIdx.x;
  uint32_t const lane_id = device::warp::get_lane_id();
  uint32_t const warp_id = tx / device::kWarpThreads;
  uint32_t const topk = params.topk;
  uint32_t const topk_b = params.topk_blocks;
  uint32_t const page_bits = params.page_bits;
  uint32_t const page_mask = (1u << page_bits) - 1u;
  uint32_t const bpp_bits = params.bpp_bits;
  uint32_t const bpp_mask = (1u << bpp_bits) - 1u;

  int32_t const* __restrict__ const table = params.page_table + static_cast<int64_t>(bx) * params.page_table_stride;
  int32_t* __restrict__ const out_tok = params.page_indices + static_cast<int64_t>(bx) * params.page_indices_stride;
  int32_t* __restrict__ const out_blks = params.out_blocks + static_cast<int64_t>(bx) * params.blocks_stride;
  int32_t* __restrict__ const out_phys = params.out_phys_blocks + static_cast<int64_t>(bx) * params.phys_stride;

  auto const transform_tok = [&](uint32_t const idx) -> int32_t {
    return (table[idx >> page_bits] << page_bits) | static_cast<int32_t>(idx & page_mask);
  };
  auto const emit_blk = [&](uint32_t const rank, uint32_t const id) {
    out_blks[rank] = static_cast<int32_t>(id);
    out_phys[rank] = (table[id >> bpp_bits] << bpp_bits) | static_cast<int32_t>(id & bpp_mask);
  };
  auto const pad_blk = [&](uint32_t const rank) {
    out_blks[rank] = kBlockPad;
    out_phys[rank] = kBlockPad;
  };

  zero_histograms<kBlockSize>(smem.histogram, tx);
  smem.bitmap[tx] = 0u;

  uint32_t const seq_len = static_cast<uint32_t>(params.seq_lens[bx]);
  uint32_t const nblocks = (seq_len + 7u) >> 3u;
  if (tx == 0u) {
    uint32_t const kept = min(nblocks, topk_b);
    uint32_t const valid = (seq_len > 0u) ? (8u * (kept - 1u) + ((seq_len - 1u) & 7u) + 1u) : 0u;
    params.out_valid_lens[bx] = static_cast<int32_t>(valid);
  }

  device::PDLWaitPrimary<kUsePDL>();

  if (seq_len <= topk && nblocks <= topk_b) {
    for (uint32_t t = tx; t < topk; t += kBlockSize) {
      out_tok[t] = (t < seq_len) ? transform_tok(t) : -1;
    }
    for (uint32_t t = tx; t < topk_b; t += kBlockSize) {
      if (t < nblocks) {
        emit_blk(t, t);
      } else {
        pad_blk(t);
      }
    }
    return device::PDLTriggerSecondary<kUsePDL>();
  }

  bf16_t const* __restrict__ const scores_row = params.scores + static_cast<int64_t>(bx) * params.score_stride;
  bf16_t const* __restrict__ const amax_row = params.amax8 + static_cast<int64_t>(bx) * params.amax8_stride;

  // Load amax8 once into registers for both token block-filtering and L20 candidate-block selection.
  uint32_t const num_vecs = (nblocks + kVecSize - 1u) / kVecSize;
  uint32_t const num_full = nblocks / kVecSize;
  uint32_t const vecs_per_thread = num_vecs / kBlockSize;
  uint32_t const vecs_rem = num_vecs % kBlockSize;
  uint32_t const vec_start = tx * vecs_per_thread + min(tx, vecs_rem);
  uint32_t const num_my = vecs_per_thread + (tx < vecs_rem ? 1u : 0u);
  uint32_t const last_blk = nblocks - 1u;
  uint32_t const last_vec = last_blk / kVecSize;
  uint32_t const last_off = last_blk & (kVecSize - 1u);

  vec_t amax_vecs[kMaxVecs];
  uint32_t last_blk_old_bits = 0u;
  bool owns_last = false;
#pragma unroll
  for (uint32_t i = 0u; i < kMaxVecs; ++i) {
    if (i >= num_my) break;
    uint32_t const v = vec_start + i;
    if (v < num_full) {
      amax_vecs[i].load(amax_row, v);
    } else {
      uint16_t const* const ptr = reinterpret_cast<uint16_t const*>(amax_row) + v * kVecSize;
      uint32_t const n = nblocks - v * kVecSize;
#pragma unroll
      for (uint32_t j = 0u; j < kVecSize / 2u; ++j) {
        amax_vecs[i][j].x = bitcast<bf16_t>((2u * j + 0u < n) ? ptr[2u * j + 0u] : static_cast<uint16_t>(kPadElem));
        amax_vecs[i][j].y = bitcast<bf16_t>((2u * j + 1u < n) ? ptr[2u * j + 1u] : static_cast<uint16_t>(kPadElem));
      }
    }
    if (v == last_vec) {
      owns_last = true;
      uint32_t const target_j = last_off >> 1u;
      bool const is_lo = (last_off & 1u) == 0u;
#pragma unroll
      for (uint32_t j = 0u; j < kVecSize / 2u; ++j) {
        if (j == target_j) {
          bf16_t const old_v = is_lo ? amax_vecs[i][j].x : amax_vecs[i][j].y;
          last_blk_old_bits = static_cast<uint32_t>(bitcast<uint16_t>(old_v));
        }
      }
    }
  }
  __syncthreads();

  // Stage A1: Token top-k Phase 1 (select top `topk` blocks using true amax8), keeping hist_msb intact.
  uint32_t num_sel_blocks = 0u;
  bool msb_built = false;
  if (seq_len > topk) {
    if (nblocks <= topk) {
      for (uint32_t b = tx; b < nblocks; b += kBlockSize) {
        smem.stage[b] = b;
      }
      num_sel_blocks = nblocks;
      __syncthreads();
    } else {
      uint32_t hits = 0u;
      uint32_t stage_off = 0u;
      uint32_t eq_total = 0u;
      radix_select_register_vecs<kBlockSize, kMaxVecs, true>(
          amax_vecs,
          num_my,
          topk,
          tx,
          warp_id,
          lane_id,
          smem.histogram,
          smem.count_gt_eq,
          smem.pivot_bin,
          smem.pivot_remain,
          hits,
          stage_off,
          eq_total);
      msb_built = true;

      uint32_t* dst = smem.stage + stage_off;
      uint32_t const elem_base = vec_start * kVecSize;
      while (hits != 0u) {
        uint32_t const e = static_cast<uint32_t>(__ffs(static_cast<int32_t>(hits))) - 1u;
        hits &= hits - 1u;
        *dst++ = elem_base + e;
      }
      __syncthreads();
      uint32_t const totals = smem.count_gt_eq;
      num_sel_blocks = (totals >> 16u) + min(totals & 0xFFFFu, eq_total);
    }
  }

  // Stage B: L20 Candidate Block Top-K + ascending bitmap sort + phys transform (reusing amax_vecs & hist_msb!).
  if (nblocks <= topk_b) {
    for (uint32_t t = tx; t < topk_b; t += kBlockSize) {
      if (t < nblocks) {
        emit_blk(t, t);
      } else {
        pad_blk(t);
      }
    }
  } else {
    // Force newest block to +inf in registers and patch 2 bins of existing hist_msb (zero re-scan!).
    if (owns_last) {
      bf16_t const pos_inf = bitcast<bf16_t>(kPosInfBits);
      uint32_t const target_j = last_off >> 1u;
      bool const is_lo = (last_off & 1u) == 0u;
#pragma unroll
      for (uint32_t i = 0u; i < kMaxVecs; ++i) {
        if (i >= num_my) break;
        if (vec_start + i == last_vec) {
#pragma unroll
          for (uint32_t j = 0u; j < kVecSize / 2u; ++j) {
            if (j == target_j) {
              if (is_lo) {
                amax_vecs[i][j].x = pos_inf;
              } else {
                amax_vecs[i][j].y = pos_inf;
              }
            }
          }
        }
      }
      if (msb_built) {
        uint32_t const old_b = last_blk_old_bits >> 8u;
        uint32_t const new_b = static_cast<uint32_t>(kPosInfBits) >> 8u;  // 0x7F
        atomicAdd(smem.histogram[0] + old_b + (old_b >> 7u) * kNegShift, static_cast<uint32_t>(-1));
        atomicAdd(smem.histogram[0] + new_b, 1u);
      }
    }
    zero_hist_row<kBlockSize>(smem.histogram[1], tx);
    __syncthreads();

    uint32_t blk_hits = 0u;
    uint32_t blk_stage_off = 0u;
    uint32_t blk_eq_total = 0u;
    if (msb_built) {
      radix_select_register_vecs<kBlockSize, kMaxVecs, false>(
          amax_vecs,
          num_my,
          topk_b,
          tx,
          warp_id,
          lane_id,
          smem.histogram,
          smem.count_gt_eq,
          smem.pivot_bin,
          smem.pivot_remain,
          blk_hits,
          blk_stage_off,
          blk_eq_total);
    } else {
      radix_select_register_vecs<kBlockSize, kMaxVecs, true>(
          amax_vecs,
          num_my,
          topk_b,
          tx,
          warp_id,
          lane_id,
          smem.histogram,
          smem.count_gt_eq,
          smem.pivot_bin,
          smem.pivot_remain,
          blk_hits,
          blk_stage_off,
          blk_eq_total);
    }

    uint32_t const elem_base = vec_start * kVecSize;
#pragma unroll
    for (uint32_t i = 0u; i < kMaxVecs; ++i) {
      uint32_t const byte_mask = (blk_hits >> (8u * i)) & 0xFFu;
      if (byte_mask != 0u) {
        uint32_t const bit_pos = elem_base + 8u * i;
        atomicOr(&smem.bitmap[bit_pos >> 5u], byte_mask << (bit_pos & 31u));
      }
    }
    __syncthreads();

    uint32_t word = smem.bitmap[tx];
    uint32_t const cnt = __popc(word);
    uint32_t const warp_inc = device::warp::inclusive_sum(cnt, lane_id);
    if (lane_id == device::kWarpThreads - 1u) smem.warp_sum[warp_id] = warp_inc;
    __syncthreads();
    uint32_t const peer_sum = (lane_id < kNumWarps) ? smem.warp_sum[lane_id] : 0u;
    uint32_t const warp_prefix = device::warp::reduce_sum(lane_id < warp_id ? peer_sum : 0u);
    uint32_t const total = device::warp::reduce_sum(peer_sum);
    uint32_t rank = warp_prefix + warp_inc - cnt;

    uint32_t const id_base = tx * 32u;
    while (word != 0u) {
      uint32_t const bit = static_cast<uint32_t>(__ffs(static_cast<int32_t>(word))) - 1u;
      word &= word - 1u;
      emit_blk(rank++, id_base + bit);
    }
    for (uint32_t t = total + tx; t < topk_b; t += kBlockSize) {
      pad_blk(t);
    }
  }

  // Stage A2: Token top-k Phase 2 (gather only `num_sel_blocks * 8` tokens from scores into registers).
  if (seq_len <= topk) {
    device::PDLTriggerSecondary<kUsePDL>();
    for (uint32_t t = tx; t < topk; t += kBlockSize) {
      out_tok[t] = (t < seq_len) ? transform_tok(t) : -1;
    }
    return;
  }

  // Reuse `amax_vecs` registers for gathered token vectors (`num_sel_blocks <= 2048` -> at most 4 vecs/thread).
  zero_histograms<kBlockSize>(smem.histogram, tx);
  uint32_t tok_bases[kMaxVecs];
  uint32_t num_my_tok = 0u;
#pragma unroll
  for (uint32_t i = 0u; i < kMaxVecs; ++i) {
    uint32_t const slot = tx + i * kBlockSize;
    if (slot >= num_sel_blocks) break;
    uint32_t const blk_id = smem.stage[slot];
    uint32_t const tok_base = blk_id * 8u;
    tok_bases[i] = tok_base;
    if (tok_base + 8u <= seq_len) {
      amax_vecs[i].load(scores_row, blk_id);
    } else {
      uint16_t const* const ptr = reinterpret_cast<uint16_t const*>(scores_row) + tok_base;
      uint32_t const n = (tok_base < seq_len) ? (seq_len - tok_base) : 0u;
#pragma unroll
      for (uint32_t j = 0u; j < kVecSize / 2u; ++j) {
        amax_vecs[i][j].x = bitcast<bf16_t>((2u * j + 0u < n) ? ptr[2u * j + 0u] : static_cast<uint16_t>(kPadElem));
        amax_vecs[i][j].y = bitcast<bf16_t>((2u * j + 1u < n) ? ptr[2u * j + 1u] : static_cast<uint16_t>(kPadElem));
      }
    }
    num_my_tok = i + 1u;
  }
  __syncthreads();

  uint32_t tok_hits = 0u;
  uint32_t tok_stage_off = 0u;
  uint32_t tok_eq_total = 0u;
  radix_select_register_vecs<kBlockSize, kMaxVecs, true>(
      amax_vecs,
      num_my_tok,
      topk,
      tx,
      warp_id,
      lane_id,
      smem.histogram,
      smem.count_gt_eq,
      smem.pivot_bin,
      smem.pivot_remain,
      tok_hits,
      tok_stage_off,
      tok_eq_total);

  uint32_t* dst = smem.stage + tok_stage_off;
#pragma unroll
  for (uint32_t i = 0u; i < kMaxVecs; ++i) {
    uint32_t byte_hits = (tok_hits >> (8u * i)) & 0xFFu;
    uint32_t const base = tok_bases[i];
    while (byte_hits != 0u) {
      uint32_t const e = static_cast<uint32_t>(__ffs(static_cast<int32_t>(byte_hits))) - 1u;
      byte_hits &= byte_hits - 1u;
      *dst++ = base + e;
    }
  }

  device::PDLTriggerSecondary<kUsePDL>();
  __syncthreads();

  uint32_t const totals = smem.count_gt_eq;
  uint32_t const num_staged = (totals >> 16u) + min(totals & 0xFFFFu, tok_eq_total);
  for (uint32_t t = tx; t < topk; t += kBlockSize) {
    out_tok[t] = (t < num_staged) ? transform_tok(smem.stage[t]) : -1;
  }
}

// ---------------------------------------------------------------------------
// Kernel 4: Identity candidate-block publisher for L <= 16k (nblocks <= topk_blocks).
// ---------------------------------------------------------------------------

struct IdentityBlocksParams {
  int32_t const* __restrict__ seq_lens;
  int32_t const* __restrict__ page_table;
  int32_t* __restrict__ out_blocks;
  int32_t* __restrict__ out_phys_blocks;
  int32_t* __restrict__ out_valid_lens;
  int64_t page_table_stride;
  int64_t blocks_stride;
  int64_t phys_stride;
  uint32_t topk_blocks;
  uint32_t bpp_bits;
};

template <bool kUsePDL>
__global__ __launch_bounds__(256, 4) void publish_identity_candidate_blocks_kernel(
    __grid_constant__ IdentityBlocksParams const params) {
  uint32_t const bx = blockIdx.x;
  uint32_t const tx = threadIdx.x;
  uint32_t const topk = params.topk_blocks;
  uint32_t const bpp_bits = params.bpp_bits;
  uint32_t const bpp_mask = (1u << bpp_bits) - 1u;

  uint32_t const seq_len = static_cast<uint32_t>(params.seq_lens[bx]);
  uint32_t const nblocks = (seq_len + 7u) >> 3u;
  if (tx == 0u) {
    uint32_t const kept = min(nblocks, topk);
    uint32_t const valid = (seq_len > 0u) ? (8u * (kept - 1u) + ((seq_len - 1u) & 7u) + 1u) : 0u;
    params.out_valid_lens[bx] = static_cast<int32_t>(valid);
  }

  device::PDLWaitPrimary<kUsePDL>();

  int32_t const* __restrict__ const table = params.page_table + static_cast<int64_t>(bx) * params.page_table_stride;
  int32_t* __restrict__ const blocks = params.out_blocks + static_cast<int64_t>(bx) * params.blocks_stride;
  int32_t* __restrict__ const phys = params.out_phys_blocks + static_cast<int64_t>(bx) * params.phys_stride;

  for (uint32_t t = tx; t < topk; t += 256u) {
    if (t < nblocks) {
      blocks[t] = static_cast<int32_t>(t);
      phys[t] = (table[t >> bpp_bits] << bpp_bits) | static_cast<int32_t>(t & bpp_mask);
    } else {
      blocks[t] = kBlockPad;
      phys[t] = kBlockPad;
    }
  }

  device::PDLTriggerSecondary<kUsePDL>();
}

}  // namespace device::bf16_block_topk

template <bool kPDL>
struct TopKBF16BlockFilteredKernel {
  static void amax_bf16(
      tvm::ffi::TensorView const scores,
      tvm::ffi::TensorView const seq_lens,
      tvm::ffi::TensorView const amax_out,
      uint32_t const block_tokens) {
    using namespace host;
    namespace impl = device::bf16_block_topk;
    auto B = SymbolicSize{"batch_size"};
    auto L = SymbolicSize{"max_seq_len"};
    auto S = SymbolicSize{"score_stride"};
    auto NB = SymbolicSize{"max_blocks"};
    auto AS = SymbolicSize{"amax_stride"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({B, L}).with_strides({S, 1}).with_dtype<bf16_t>().with_device(device_).verify(scores);
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(seq_lens);
    TensorMatcher({B, NB}).with_strides({AS, 1}).with_dtype<bf16_t>().with_device(device_).verify(amax_out);
    CHECK_HOST(block_tokens == 8u || block_tokens == 16u) << "block_tokens must be 8 or 16";
    CHECK_HOST(S.unwrap() % impl::kVecSize == 0) << "score_stride must be 8-aligned";

    uint32_t const max_len = static_cast<uint32_t>(L.unwrap());
    uint32_t const max_blocks = (max_len + block_tokens - 1u) / block_tokens;
    CHECK_HOST(static_cast<uint64_t>(NB.unwrap()) >= max_blocks);

    impl::AmaxParams const params{
        .scores = static_cast<bf16_t const*>(scores.data_ptr()),
        .seq_lens = static_cast<int32_t const*>(seq_lens.data_ptr()),
        .amax_out = static_cast<bf16_t*>(amax_out.data_ptr()),
        .score_stride = S.unwrap(),
        .amax_stride = AS.unwrap(),
        .max_blocks = max_blocks,
    };

    uint32_t const batch = static_cast<uint32_t>(B.unwrap());
    uint32_t const max_vecs = (max_len + 7u) >> 3u;
    uint32_t const chunks = (max_vecs + 1023u) / 1024u;
    if (batch == 0u || chunks == 0u) return;
    dim3 const grid{chunks, batch, 1u};
    DLDevice const dev = device_.unwrap();
    if (block_tokens == 8u) {
      LaunchKernel(grid, 256u, dev).config({.use_pdl = kPDL}).launch(impl::amax_bf16_128b_kernel<kPDL, 8u>, params);
    } else {
      LaunchKernel(grid, 256u, dev).config({.use_pdl = kPDL}).launch(impl::amax_bf16_128b_kernel<kPDL, 16u>, params);
    }
  }

  static void transform_filtered_16(
      tvm::ffi::TensorView const scores,
      tvm::ffi::TensorView const amax16,
      tvm::ffi::TensorView const seq_lens,
      tvm::ffi::TensorView const page_table,
      tvm::ffi::TensorView const page_indices,
      uint32_t const page_size) {
    using namespace host;
    namespace impl = device::bf16_block_topk;
    auto B = SymbolicSize{"batch_size"};
    auto L = SymbolicSize{"max_seq_len"};
    auto S = SymbolicSize{"score_stride"};
    auto NB = SymbolicSize{"max_blocks"};
    auto AS = SymbolicSize{"amax_stride"};
    auto K = SymbolicSize{"topk"};
    auto O = SymbolicSize{"page_indices_stride"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({B, L}).with_strides({S, 1}).with_dtype<bf16_t>().with_device(device_).verify(scores);
    TensorMatcher({B, NB}).with_strides({AS, 1}).with_dtype<bf16_t>().with_device(device_).verify(amax16);
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(seq_lens);
    TensorMatcher({B, -1}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(device_).verify(page_table);
    TensorMatcher({B, K}).with_strides({O, 1}).with_dtype<int32_t>().with_device(device_).verify(page_indices);

    CHECK_HOST(std::has_single_bit(page_size)) << "page_size must be a power of 2";
    CHECK_HOST(S.unwrap() % 16 == 0) << "score_stride must be 16-aligned";
    CHECK_HOST(AS.unwrap() % impl::kVecSize == 0) << "amax_stride must be 8-aligned";
    uint32_t const topk = static_cast<uint32_t>(K.unwrap());
    uint64_t const max_blocks = static_cast<uint64_t>(NB.unwrap());
    CHECK_HOST(topk > 0u && topk <= 1024u);

    impl::BlockFilteredParams const params{
        .scores = static_cast<bf16_t const*>(scores.data_ptr()),
        .amax = static_cast<bf16_t const*>(amax16.data_ptr()),
        .seq_lens = static_cast<int32_t const*>(seq_lens.data_ptr()),
        .page_table = static_cast<int32_t const*>(page_table.data_ptr()),
        .page_indices = static_cast<int32_t*>(page_indices.data_ptr()),
        .score_stride = S.unwrap(),
        .amax_stride = AS.unwrap(),
        .page_table_stride = page_table.stride(0),
        .page_indices_stride = O.unwrap(),
        .topk = topk,
        .page_bits = static_cast<uint32_t>(std::countr_zero(page_size)),
    };

    uint32_t const batch = static_cast<uint32_t>(B.unwrap());
    DLDevice const dev = device_.unwrap();
    if (max_blocks <= 8192u && topk <= 512u) {
      LaunchKernel(batch, 256u, dev)
          .config({.use_pdl = kPDL})
          .launch(impl::topk_bf16_block_filtered_16_kernel<kPDL, 256u, 4u>, params);
    } else {
      CHECK_HOST(max_blocks <= 16384u) << "amax16 supports up to 16384 blocks (256k tokens)";
      LaunchKernel(batch, 512u, dev)
          .config({.use_pdl = kPDL})
          .launch(impl::topk_bf16_block_filtered_16_kernel<kPDL, 512u, 2u>, params);
    }
  }

  static void topk_and_publish_from_amax8(
      tvm::ffi::TensorView const scores,
      tvm::ffi::TensorView const amax8,
      tvm::ffi::TensorView const seq_lens,
      tvm::ffi::TensorView const page_table,
      tvm::ffi::TensorView const page_indices,
      tvm::ffi::TensorView const out_blocks,
      tvm::ffi::TensorView const out_phys_blocks,
      tvm::ffi::TensorView const out_valid_lens,
      uint32_t const page_size) {
    using namespace host;
    namespace impl = device::bf16_block_topk;
    auto B = SymbolicSize{"batch_size"};
    auto L = SymbolicSize{"max_seq_len"};
    auto S = SymbolicSize{"score_stride"};
    auto NB = SymbolicSize{"max_blocks"};
    auto AS = SymbolicSize{"amax8_stride"};
    auto K = SymbolicSize{"topk"};
    auto O = SymbolicSize{"page_indices_stride"};
    auto KB = SymbolicSize{"topk_blocks"};
    auto Sb = SymbolicSize{"blocks_stride"};
    auto Sp = SymbolicSize{"phys_stride"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({B, L}).with_strides({S, 1}).with_dtype<bf16_t>().with_device(device_).verify(scores);
    TensorMatcher({B, NB}).with_strides({AS, 1}).with_dtype<bf16_t>().with_device(device_).verify(amax8);
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(seq_lens);
    TensorMatcher({B, -1}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(device_).verify(page_table);
    TensorMatcher({B, K}).with_strides({O, 1}).with_dtype<int32_t>().with_device(device_).verify(page_indices);
    TensorMatcher({B, KB}).with_strides({Sb, 1}).with_dtype<int32_t>().with_device(device_).verify(out_blocks);
    TensorMatcher({B, KB}).with_strides({Sp, 1}).with_dtype<int32_t>().with_device(device_).verify(out_phys_blocks);
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(out_valid_lens);

    CHECK_HOST(std::has_single_bit(page_size) && page_size >= 8u);
    CHECK_HOST(S.unwrap() % impl::kVecSize == 0) << "score_stride must be 8-aligned";
    CHECK_HOST(AS.unwrap() % impl::kVecSize == 0) << "amax8_stride must be 8-aligned";
    uint32_t const topk = static_cast<uint32_t>(K.unwrap());
    uint32_t const topk_b = static_cast<uint32_t>(KB.unwrap());
    uint32_t const max_len = static_cast<uint32_t>(L.unwrap());
    uint32_t const max_blocks = (max_len + 7u) >> 3u;
    CHECK_HOST(topk > 0u && topk <= impl::kMaxTopK);
    CHECK_HOST(topk_b > 0u && topk_b <= impl::kMaxTopK);
    CHECK_HOST(static_cast<uint64_t>(NB.unwrap()) >= max_blocks);

    impl::FusedL20FromAmax8Params const params{
        .scores = static_cast<bf16_t const*>(scores.data_ptr()),
        .amax8 = static_cast<bf16_t const*>(amax8.data_ptr()),
        .seq_lens = static_cast<int32_t const*>(seq_lens.data_ptr()),
        .page_table = static_cast<int32_t const*>(page_table.data_ptr()),
        .page_indices = static_cast<int32_t*>(page_indices.data_ptr()),
        .out_blocks = static_cast<int32_t*>(out_blocks.data_ptr()),
        .out_phys_blocks = static_cast<int32_t*>(out_phys_blocks.data_ptr()),
        .out_valid_lens = static_cast<int32_t*>(out_valid_lens.data_ptr()),
        .score_stride = S.unwrap(),
        .amax8_stride = AS.unwrap(),
        .page_table_stride = page_table.stride(0),
        .page_indices_stride = O.unwrap(),
        .blocks_stride = Sb.unwrap(),
        .phys_stride = Sp.unwrap(),
        .topk = topk,
        .topk_blocks = topk_b,
        .page_bits = static_cast<uint32_t>(std::countr_zero(page_size)),
        .bpp_bits = static_cast<uint32_t>(std::countr_zero(page_size / 8u)),
    };

    uint32_t const batch = static_cast<uint32_t>(B.unwrap());
    DLDevice const dev = device_.unwrap();
    if (max_blocks <= 16384u) {
      LaunchKernel(batch, 512u, dev)
          .config({.use_pdl = kPDL})
          .launch(impl::topk_and_publish_from_amax8_kernel<kPDL, 512u, 2u>, params);
    } else {
      CHECK_HOST(max_blocks <= 32768u) << "topk_and_publish_from_amax8 supports up to 32768 blocks (256k tokens)";
      LaunchKernel(batch, 1024u, dev)
          .config({.use_pdl = kPDL})
          .launch(impl::topk_and_publish_from_amax8_kernel<kPDL, 1024u, 1u>, params);
    }
  }

  static void publish_identity_blocks(
      tvm::ffi::TensorView const seq_lens,
      tvm::ffi::TensorView const page_table,
      tvm::ffi::TensorView const out_blocks,
      tvm::ffi::TensorView const out_phys_blocks,
      tvm::ffi::TensorView const out_valid_lens,
      uint32_t const page_size) {
    using namespace host;
    namespace impl = device::bf16_block_topk;
    auto B = SymbolicSize{"batch_size"};
    auto K = SymbolicSize{"topk_blocks"};
    auto Sb = SymbolicSize{"blocks_stride"};
    auto Sp = SymbolicSize{"phys_stride"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(seq_lens);
    TensorMatcher({B, -1}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(device_).verify(page_table);
    TensorMatcher({B, K}).with_strides({Sb, 1}).with_dtype<int32_t>().with_device(device_).verify(out_blocks);
    TensorMatcher({B, K}).with_strides({Sp, 1}).with_dtype<int32_t>().with_device(device_).verify(out_phys_blocks);
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(out_valid_lens);

    CHECK_HOST(std::has_single_bit(page_size) && page_size >= 8u);
    uint32_t const topk = static_cast<uint32_t>(K.unwrap());
    CHECK_HOST(topk > 0u && topk <= impl::kMaxTopK);

    impl::IdentityBlocksParams const params{
        .seq_lens = static_cast<int32_t const*>(seq_lens.data_ptr()),
        .page_table = static_cast<int32_t const*>(page_table.data_ptr()),
        .out_blocks = static_cast<int32_t*>(out_blocks.data_ptr()),
        .out_phys_blocks = static_cast<int32_t*>(out_phys_blocks.data_ptr()),
        .out_valid_lens = static_cast<int32_t*>(out_valid_lens.data_ptr()),
        .page_table_stride = page_table.stride(0),
        .blocks_stride = Sb.unwrap(),
        .phys_stride = Sp.unwrap(),
        .topk_blocks = topk,
        .bpp_bits = static_cast<uint32_t>(std::countr_zero(page_size / 8u)),
    };

    uint32_t const batch = static_cast<uint32_t>(B.unwrap());
    LaunchKernel(batch, 256u, device_.unwrap())
        .config({.use_pdl = kPDL})
        .launch(impl::publish_identity_candidate_blocks_kernel<kPDL>, params);
  }
};

}  // namespace sglang
