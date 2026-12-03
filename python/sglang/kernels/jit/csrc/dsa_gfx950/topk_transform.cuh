/// Top-k(2048) + page transform for the gfx950 DSA indexer, adapted from aiter's
/// coop_topk.cuh (MIT).  aiter runs one block per row; this splits a row across
/// G blocks that agree without communicating, via paged_mqa_logits.cuh's
/// histogram.  Also exports hist_stride: the ghist row stride is a compile-time
/// property of this kernel and the workspace must be sized on it.

#pragma once

#ifndef USE_ROCM
#error "topk_transform.cuh targets gfx950; it is wave64 DPP and HIP occupancy"
#endif

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>

namespace sglang {

namespace dsa_gfx950::topk {

constexpr uint32_t TOPK = 2048u;
// Coarse bin width, in bits of the fp16 ordered key: trades candidate-set size
// against global-histogram traffic.
#ifndef DSA_TOPK_HIST_BITS
#define DSA_TOPK_HIST_BITS 12
#endif
constexpr uint32_t HIST_BITS = (uint32_t)DSA_TOPK_HIST_BITS;
constexpr uint32_t HIST_BINS = 1u << HIST_BITS;
constexpr uint32_t LOW_BITS = 16u - HIST_BITS;
// Hierarchical (two-level) threshold.
constexpr uint32_t CBITS = 6u;
constexpr uint32_t CBINS = 1u << CBITS;                // 64, one wave wide
constexpr uint32_t FINE_PER_CRS = HIST_BINS >> CBITS;  // 64 at HIST_BITS=12
static_assert(HIST_BITS >= CBITS, "coarse must be no wider than the fine histogram");
static_assert(FINE_PER_CRS <= 64u, "the fine group must fit in one wave");
// Row stride of the ghist workspace: the fine histogram followed by the coarse
// summary.  Both halves are zeroed by whoever owns the reset.
constexpr uint32_t GH_STRIDE = HIST_BINS + CBINS;
constexpr uint32_t GH_CRS_OFF = HIST_BINS;
#ifndef DSA_TOPK_BS
#define DSA_TOPK_BS 256
#endif
constexpr uint32_t BS = (uint32_t)DSA_TOPK_BS;  // threads per block
constexpr uint32_t RADIX = 256u;                // refinement radix
static_assert(BS % 64u == 0u, "BS must be a whole number of wave64 waves");
static_assert(BS >= 64u && BS <= 1024u, "HIP workgroup bound");
#ifndef DSA_TOPK_STAGE
#define DSA_TOPK_STAGE 512
#endif
constexpr uint32_t STAGE = (uint32_t)DSA_TOPK_STAGE;
// Candidates held in LDS by the refinement.  Above this it streams from global,
// which only happens on inputs where one coarse bin holds > REF_CAP elements.
constexpr uint32_t REF_CAP = 2048u;
// Candidate count up to which the refinement uses the O(n^2) rank method
// instead of the radix rounds.  See refine_row.
#ifndef DSA_TOPK_RANK_CAP
#define DSA_TOPK_RANK_CAP 256
#endif
constexpr uint32_t RANK_CAP = (uint32_t)DSA_TOPK_RANK_CAP;
// The parallel rank puts one thread on one j.
static_assert(RANK_CAP <= BS, "the parallel rank needs a thread per candidate");
// Per-row counters are padded to their own cache line, and the two counters a
// block updates live in one 8-byte word, so a block reserves output space with
// ONE returning global atomic instead of two and rows do not false-share.
constexpr uint32_t RC_STRIDE = 32u;
constexpr uint32_t RC_WIN = 0u;   // winners emitted so far
constexpr uint32_t RC_CAND = 1u;  // candidates appended so far
constexpr uint32_t RC_ARR = 4u;   // a split row's arrivals: the last one refines
constexpr uint32_t RC_DEP = 5u;   // blocks done reading a row's counters: the last resets
// A threshold bin over REF_CAP keys would leave the refinement streaming them
// from global in one block, hundreds of us on clustered rows.  k_scatter only
// counts such a row's bin on the keys' next SUB_BITS bits and records the bin;
// k_refine scans it on the finer threshold those counts give.
constexpr uint32_t SUB_BITS = 4u;
constexpr uint32_t SUB_BINS = 1u << SUB_BITS;
constexpr uint32_t SUB_SHIFT = LOW_BITS - SUB_BITS;
static_assert(LOW_BITS >= SUB_BITS, "the sub-bins split the threshold bin's low key bits");
constexpr uint32_t RC_THR = 6u;    // a split row's threshold bin + 1, else 0
constexpr uint32_t RC_ABOVE = 7u;  // a split row's keys above that bin
constexpr uint32_t RC_SUB = 16u;   // SUB_BINS counts, one 64-byte line
static_assert(RC_SUB % 16u == 0u && RC_SUB + SUB_BINS <= RC_STRIDE, "the sub-bins must fit the row's counters");

// PTMODE 2 stages a window of the page table in LDS.  A block's slice is
// contiguous, so every position it can emit lies in one span of the table.
constexpr uint32_t PT_WIN = 256u;

__device__ __forceinline__ uint32_t order_key32(float x) {
  uint32_t bits = __float_as_uint(x);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// Ordered 16-bit key of x rounded to fp16.  __float2half_rn is monotonic, so
// key16(a) <= key16(b) whenever a <= b, which is what makes the three-way
// split in K2 sound.
__device__ __forceinline__ uint32_t order_key16(float x) {
  __half h = __float2half_rn(x);
  unsigned short bits = __half_as_ushort(h);
  unsigned short key = (bits & 0x8000) ? (unsigned short)(~bits) : (unsigned short)(bits | 0x8000);
  return (uint32_t)key;
}

// Physical KV slot of a row-relative position: pt64[row][p >> 6] * 64 + (p &
// 63) for page_size 64, which is the definition of page_table_1.  PB/PM carry
// the shift and mask so page_size 1 collapses to the identity.
__device__ __forceinline__ int32_t
slot_of(const int32_t* __restrict__ pt, uint32_t pos, uint32_t page_bits, uint32_t page_mask) {
  return (pt[pos >> page_bits] << page_bits) | (int32_t)(pos & page_mask);
}

struct Slice {
  uint32_t start, len;
};

// This block's slice, cut on float4 boundaries so every load from a 16B-aligned
// row stays 16B aligned.
__device__ __forceinline__ Slice slice_of(uint32_t row_len, uint32_t g, uint32_t G) {
  const uint32_t units = (row_len + 3u) / 4u;
  const uint32_t base = units / G;
  const uint32_t extra = units % G;
  const uint32_t my_u = base + (g < extra ? 1u : 0u);
  const uint32_t off_u = g * base + (g < extra ? g : extra);
  Slice s{};
  s.start = off_u * 4u;
  s.len = s.start >= row_len ? 0u : min(my_u * 4u, row_len - s.start);
  return s;
}

template <typename Op>
__device__ __forceinline__ void scan_slice(const float* __restrict__ in, Slice sl, Op op) {
  const uint32_t tx = threadIdx.x;
  // A view's row off 16B (logits[:, 1:], an odd row stride) loads a float at a time.
  if ((reinterpret_cast<uintptr_t>(in) & 15u) != 0u) {
    for (uint32_t t = tx; t < sl.len; t += BS) {
      op(in[sl.start + t], sl.start + t);
    }
    return;
  }
  const uint32_t vec_len = sl.len & ~3u;
  const float4* in4 = reinterpret_cast<const float4*>(in + sl.start);
  const uint32_t n4 = vec_len >> 2;

  uint32_t i = tx;
  for (; i + 3u * BS < n4; i += 4u * BS) {
    const float4 v0 = in4[i];
    const float4 v1 = in4[i + BS];
    const float4 v2 = in4[i + 2u * BS];
    const float4 v3 = in4[i + 3u * BS];
    const float4 vv[4] = {v0, v1, v2, v3};
#pragma unroll
    for (uint32_t u = 0; u < 4u; ++u) {
      const float4 v = vv[u];
      const float vals[4] = {v.x, v.y, v.z, v.w};
      const uint32_t bpos = sl.start + ((i + u * BS) << 2);
#pragma unroll
      for (uint32_t j = 0; j < 4u; ++j) {
        op(vals[j], bpos + j);
      }
    }
  }
  for (; i < n4; i += BS) {
    const float4 v = in4[i];
    const float vals[4] = {v.x, v.y, v.z, v.w};
    const uint32_t bpos = sl.start + (i << 2);
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
      op(vals[j], bpos + j);
    }
  }
  for (uint32_t t = vec_len + tx; t < sl.len; t += BS) {
    op(in[sl.start + t], sl.start + t);
  }
}

constexpr uint32_t WAVE = 64u;  // gfx950
constexpr uint32_t NWAVE = BS / WAVE;

__device__ __forceinline__ void hist_add_agg(uint32_t* hist, uint32_t bin) {
  const uint64_t active = __ballot(1);
  const int leader = __ffsll((unsigned long long)active) - 1;
  const uint32_t lead_bin = __shfl(bin, leader, WAVE);
  if (__all(bin == lead_bin)) {
    if ((int)(threadIdx.x % WAVE) == leader) {
      atomicAdd(&hist[lead_bin], (uint32_t)__popcll(active));
    }
  } else {
    atomicAdd(&hist[bin], 1u);
  }
}

template <uint32_t NB>
__device__ __forceinline__ void find_thr(
    const uint32_t* __restrict__ hist,
    uint32_t* __restrict__ wtot,
    uint32_t want,
    uint32_t* out_thr,
    uint32_t* out_above) {
  static_assert(NB % BS == 0, "each thread owns a whole run of bins");
  constexpr uint32_t PER = NB / BS;
  const uint32_t tx = threadIdx.x;
  const uint32_t lane = tx % WAVE;
  const uint32_t wv = tx / WAVE;

  uint32_t local[PER];
  uint32_t mine = 0;
#pragma unroll
  for (uint32_t j = 0; j < PER; ++j) {
    local[j] = hist[tx * PER + j];
    mine += local[j];
  }

  uint32_t incl = mine;
#pragma unroll
  for (uint32_t o = 1; o < WAVE; o <<= 1) {
    const uint32_t nv = __shfl_up(incl, o, WAVE);
    if (lane >= o) {
      incl += nv;
    }
  }
  if (lane == WAVE - 1u) {
    wtot[wv] = incl;
  }
  __syncthreads();

  uint32_t base = 0, total = 0;
#pragma unroll
  for (uint32_t w = 0; w < NWAVE; ++w) {
    const uint32_t t = wtot[w];
    if (w < wv) {
      base += t;
    }
    total += t;
  }
  uint32_t acc = total - (base + incl);  // strictly above this thread's group

#pragma unroll
  for (int j = (int)PER - 1; j >= 0; --j) {
    const uint32_t c = local[j];
    if (acc < want && acc + c >= want) {
      *out_thr = tx * PER + (uint32_t)j;
      *out_above = acc;
    }
    acc += c;
  }
  __syncthreads();  // wtot[] is scratch and out_thr/out_above must be visible
}

__device__ __forceinline__ uint32_t wave_suffix_sum(uint32_t v) {
  const uint32_t lane = threadIdx.x & (WAVE - 1u);
#pragma unroll
  for (uint32_t o = 1; o < WAVE; o <<= 1) {
    const uint32_t t = __shfl_down(v, o, WAVE);
    v += (lane + o < WAVE) ? t : 0u;
  }
  return v;
}

// The same threshold as find_thr<HIST_BINS>, from two levels, bit-identical.
// A histogram written without its coarse summary fails silently, so lane 0's
// suffix sum must equal row_len; on mismatch the bin is HIER_BAD.
constexpr uint32_t HIER_BAD = 0xFFFFFFFFu;

// The threshold bin, the keys strictly above it, and the keys in it.
struct Thr {
  uint32_t bin, above, count;
};

__device__ __forceinline__ Thr find_thr_hier_impl(
    const uint32_t* __restrict__ gh, uint32_t hcopies, uint32_t want, uint32_t crs, uint32_t total_must_be) {
  const uint32_t lane = threadIdx.x & (WAVE - 1u);

  const uint32_t s = wave_suffix_sum(crs);
  if (__shfl(s, 0, WAVE) != total_must_be) {
    return Thr{HIER_BAD, 0u, 0u};
  }
  uint32_t sn = __shfl_down(s, 1, WAVE);
  if (lane == WAVE - 1u) {
    sn = 0u;
  }
  const uint64_t b1 = __ballot(s >= want && sn < want);
  // Cannot be empty (total == row_len > want and lane 63 sees sn == 0), but a
  // zero ballot would index gh at -1, so it degrades to bin 0 -- which is also
  // what find_thr leaves in *out_thr when it finds nothing.
  const uint32_t j = b1 ? (uint32_t)(__ffsll((unsigned long long)b1) - 1) : 0u;
  const uint32_t abv = b1 ? __shfl(sn, (int)j, WAVE) : 0u;

  // level 2 -- the FINE_PER_CRS fine bins under coarse bin j.  Lanes past the
  // group contribute 0, so they can never satisfy the predicate (want2 >= 1).
  const uint32_t* fine = gh + j * FINE_PER_CRS + lane;
  uint32_t f = 0u;
  if (lane < FINE_PER_CRS) {
    for (uint32_t c = 0; c < hcopies; ++c) {
      f += fine[c * GH_STRIDE];
    }
  }
  const uint32_t sf = wave_suffix_sum(f);
  uint32_t sfn = __shfl_down(sf, 1, WAVE);
  if (lane == WAVE - 1u) {
    sfn = 0u;
  }
  const uint32_t want2 = want - abv;
  const uint64_t b2 = __ballot(sf >= want2 && sfn < want2);
  const uint32_t l = b2 ? (uint32_t)(__ffsll((unsigned long long)b2) - 1) : 0u;
  return Thr{j * FINE_PER_CRS + l, abv + __shfl(sfn, (int)l, WAVE), __shfl(f, (int)l, WAVE)};
}

// Exact refinement of the threshold bin + padding.

__device__ __forceinline__ float ld_val(const float* p) {
  return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ int32_t ld_idx(const int32_t* p) {
  return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

template <bool IN_LDS>
__device__ __forceinline__ void refine_core(
    uint32_t n,
    uint32_t above,
    uint32_t remain,
    const uint32_t* __restrict__ s_key,
    const int32_t* __restrict__ s_slot,
    const float* __restrict__ cv,
    const int32_t* __restrict__ ci,
    int32_t* __restrict__ o,
    uint32_t* __restrict__ s_hist,
    uint32_t* __restrict__ s_grp,
    uint32_t* s_thr,
    uint32_t* s_above,
    uint32_t* s_emit) {
  const uint32_t tx = threadIdx.x;

  if (remain == 0 || n <= remain) {
    // Defensive: the threshold guarantees n >= remain, so this is the
    // degenerate path only.  Emit everything we have, then pad.
    for (uint32_t i = tx; i < n; i += BS) {
      const uint32_t p = above + i;
      if (p < TOPK) {
        o[p] = IN_LDS ? s_slot[i] : ld_idx(&ci[i]);
      }
    }
    __syncthreads();
    for (uint32_t i = above + n + tx; i < TOPK; i += BS) {
      o[i] = -1;
    }
    return;
  }

  uint32_t prefix = 0;
  for (int r = 0; r < 4; ++r) {
    const uint32_t sh = 24u - (uint32_t)r * 8u;

    for (uint32_t i = tx; i < RADIX; i += BS) {
      s_hist[i] = 0u;
    }
    if (tx == 0) {
      *s_thr = 0;
      *s_above = 0;
    }
    __syncthreads();

    for (uint32_t i = tx; i < n; i += BS) {
      const uint32_t key = IN_LDS ? s_key[i] : order_key32(ld_val(&cv[i]));
      const bool in_play = (r == 0) || (((key >> (sh + 8u)) << (sh + 8u)) == prefix);
      if (in_play) {
        hist_add_agg(s_hist, (key >> sh) & 0xFFu);
      }
    }
    __syncthreads();

    find_thr<RADIX>(s_hist, s_grp, remain, s_thr, s_above);

    const uint32_t thr = *s_thr;
    const uint32_t abv = *s_above;
    // Both reads must complete before any thread can reach the next round's
    // reset of *s_thr / *s_above at the top of this loop.  The `continue` below
    // has no barrier after it, so without this a thread that took it would zero
    // *s_thr while a lagging wave was still reading it, and that wave would
    // carry `prefix |= 0` into every later round.
    __syncthreads();

    // Nothing above the threshold bin settles no winner, so the emit scan
    // would find nothing.  Skipping it matters on clustered rows, where the
    // early rounds are exactly this case.
    if (abv == 0 && r != 3) {
      prefix |= (thr << sh);
      continue;
    }

    for (uint32_t i = tx; i < n; i += BS) {
      const uint32_t key = IN_LDS ? s_key[i] : order_key32(ld_val(&cv[i]));
      const bool in_play = (r == 0) || (((key >> (sh + 8u)) << (sh + 8u)) == prefix);
      if (!in_play) {
        continue;
      }
      if (((key >> sh) & 0xFFu) > thr) {
        const uint32_t p = atomicAdd(s_emit, 1u);
        if (p < TOPK) {
          o[p] = IN_LDS ? s_slot[i] : ld_idx(&ci[i]);
        }
      }
    }
    __syncthreads();
    if (r == 3) {
      // Survivors in the last threshold bin are numerically equal, so any of
      // them is a correct answer, but only behind every winner: in the same
      // pass a tie could take the slot of a larger key.  The TopK bound on
      // the cursor enforces the quota.
      for (uint32_t i = tx; i < n; i += BS) {
        const uint32_t key = IN_LDS ? s_key[i] : order_key32(ld_val(&cv[i]));
        if (key == (prefix | thr)) {
          const uint32_t p = atomicAdd(s_emit, 1u);
          if (p < TOPK) {
            o[p] = IN_LDS ? s_slot[i] : ld_idx(&ci[i]);
          }
        }
      }
      __syncthreads();
    }

    prefix |= (thr << sh);
    remain -= abv;
    if (remain == 0) {
      break;
    }
  }

  __syncthreads();
  // The emit loop above already wrote o[above .. *s_emit) directly, so all
  // that is left is the -1 padding.
  const uint32_t filled = *s_emit < TOPK ? *s_emit : TOPK;
  for (uint32_t i = filled + tx; i < TOPK; i += BS) {
    o[i] = -1;
  }
}

// Exact rank of the boundary candidates, bit-identical to the serial rank.
// Under PRANK the PB blocks of a row each rank every PB-th candidate.  Only the
// i axis is partitioned -- rank_i sums over ALL j in EVERY block -- so a
// candidate on a partition boundary is still ranked against the full set.
template <bool PRANK = false>
__device__ __forceinline__ void refine_row(
    uint32_t row,
    uint32_t above,
    uint32_t n_raw,
    uint32_t cap,
    const int32_t* __restrict__ cand_idx,
    const float* __restrict__ cand_val,
    int32_t* __restrict__ o,
    uint32_t* __restrict__ s_hist,
    uint32_t* __restrict__ s_grp,
    uint32_t* __restrict__ s_key,
    int32_t* __restrict__ s_slot,
    uint32_t* s_thr,
    uint32_t* s_above,
    uint32_t* s_emit,
    int32_t pre_slot,
    float pre_val,
    uint32_t pb,
    uint32_t PB) {
  const uint32_t tx = threadIdx.x;
  const int32_t* __restrict__ ci = cand_idx + (size_t)row * cap;
  const float* __restrict__ cv = cand_val + (size_t)row * cap;

  const uint32_t n = n_raw > cap ? cap : n_raw;
  const uint32_t remain = above < TOPK ? TOPK - above : 0u;

  if (tx == 0) {
    *s_emit = above;
  }

  const bool in_lds = (n <= REF_CAP);
  if (in_lds) {
    // The caller has already issued cand_idx[tx] / cand_val[tx] without
    // waiting for `n`, collapsing row_ends -> cursor -> candidates into one
    // round trip.
    if (tx < n) {
      s_key[tx] = order_key32(pre_val);
      s_slot[tx] = pre_slot;
    }
    for (uint32_t i = tx + BS; i < n; i += BS) {
      s_key[i] = order_key32(ld_val(&cv[i]));
      s_slot[i] = ld_idx(&ci[i]);  // k_scatter already translated it
    }
  }
  __syncthreads();

  if (in_lds && n <= RANK_CAP && remain != 0 && n > remain) {
    if constexpr (PRANK) {
      const uint32_t lane = tx & (WAVE - 1u);
      const uint32_t wv = tx / WAVE;
      const uint32_t kj = (tx < n) ? s_key[tx] : 0u;
      for (uint32_t i = pb; i < n; i += PB) {
        const uint32_t ki = s_key[i];  // block-uniform read
        const bool p = (tx < n) && ((kj > ki) || (kj == ki && tx < i));
        const uint64_t m = __ballot(p);
        if (lane == 0) {
          s_grp[wv] = (uint32_t)__popcll((unsigned long long)m);
        }
        __syncthreads();
        uint32_t rank = 0;
#pragma unroll
        for (uint32_t q = 0; q < NWAVE; ++q) {
          rank += s_grp[q];
        }
        if (tx == 0 && rank < remain) {
          o[above + rank] = s_slot[i];
        }
        __syncthreads();  // s_grp is reused by the next i
      }
      return;
    }
    for (uint32_t i = tx; i < n; i += BS) {
      const uint32_t ki = s_key[i];
      uint32_t rank = 0;
      uint32_t j = 0;
      // Unrolled by 8: the naive loop waits on each LDS read, so it runs at
      // LDS latency rather than throughput.
      for (; j + 8u <= n; j += 8u) {
        const uint32_t k0 = s_key[j + 0], k1 = s_key[j + 1];
        const uint32_t k2 = s_key[j + 2], k3 = s_key[j + 3];
        const uint32_t k4 = s_key[j + 4], k5 = s_key[j + 5];
        const uint32_t k6 = s_key[j + 6], k7 = s_key[j + 7];
        rank += (k0 > ki) || (k0 == ki && (j + 0u) < i);
        rank += (k1 > ki) || (k1 == ki && (j + 1u) < i);
        rank += (k2 > ki) || (k2 == ki && (j + 2u) < i);
        rank += (k3 > ki) || (k3 == ki && (j + 3u) < i);
        rank += (k4 > ki) || (k4 == ki && (j + 4u) < i);
        rank += (k5 > ki) || (k5 == ki && (j + 5u) < i);
        rank += (k6 > ki) || (k6 == ki && (j + 6u) < i);
        rank += (k7 > ki) || (k7 == ki && (j + 7u) < i);
      }
      for (; j < n; ++j) {
        const uint32_t kj = s_key[j];
        rank += (kj > ki) || (kj == ki && j < i);
      }
      if (rank < remain) {
        o[above + rank] = s_slot[i];
      }
    }
  } else if (PRANK && pb != 0u) {
    // The radix fallback emits through a shared cursor and pads o[..TOPK):
    // one block's work by construction, so the rest of the row returns here.
  } else if (in_lds) {
    refine_core<true>(n, above, remain, s_key, s_slot, cv, ci, o, s_hist, s_grp, s_thr, s_above, s_emit);
  } else {
    refine_core<false>(n, above, remain, s_key, s_slot, cv, ci, o, s_hist, s_grp, s_thr, s_above, s_emit);
  }
}

// K2: threshold + scatter (page gather folded into the emit)

// Stage this block's span of the row's page table into LDS (PTMODE 2 only).
// A block's slice is contiguous, so the window is [pt_base, pt_base + npt).
__device__ __forceinline__ void stage_pt_window(
    int32_t* __restrict__ s_pt, const int32_t* __restrict__ pt_row, Slice sl, uint32_t pt_base, uint32_t page_bits) {
  const uint32_t want = sl.len ? (((sl.start + sl.len - 1u) >> page_bits) - pt_base + 1u) : 0u;
  const uint32_t npt = want < PT_WIN ? want : PT_WIN;
  for (uint32_t i = threadIdx.x; i < npt; i += BS) {
    s_pt[i] = pt_row[pt_base + i];
  }
}

// Add this block's LDS histogram into the row's ghist, the coarse summary and the
// nonzero fine bins only, as paged_mqa_logits.cuh's epilogue does.
__device__ __forceinline__ void flush_hist(const uint32_t* __restrict__ s_hist, uint32_t* __restrict__ gh) {
  constexpr uint32_t PER = HIST_BINS / BS;
  constexpr uint32_t CSH = HIST_BITS - CBITS;
  constexpr uint32_t GRP = BS / CBINS;
  static_assert(HIST_BINS % BS == 0 && BS >= CBINS, "each thread owns a whole run of bins");
  static_assert(PER <= CBINS && (FINE_PER_CRS % PER) == 0, "a thread's run must sit inside one coarse bin");
  const uint32_t tx = threadIdx.x;
  const uint32_t g0 = tx * PER;
  uint32_t acc = 0u;
#pragma unroll
  for (uint32_t j = 0; j < PER; ++j) {
    acc += s_hist[g0 + j];
  }
#pragma unroll
  for (uint32_t o = GRP >> 1; o >= 1u; o >>= 1) {
    acc += __shfl_down(acc, o, WAVE);
  }
  if ((tx & (GRP - 1u)) == 0u && acc) {
    atomicAdd(&gh[GH_CRS_OFF + (g0 >> CSH)], acc);
  }
  // A row has at most 2^31 keys, so the low word of a pair never carries.
  for (uint32_t i = tx; i < HIST_BINS / 2u; i += BS) {
    const unsigned long long vv = (unsigned long long)s_hist[2u * i] | ((unsigned long long)s_hist[2u * i + 1u] << 32);
    if (vv) {
      atomicAdd((unsigned long long*)(gh + 2u * i), vv);
    }
  }
}

// The keys of a row, [0, row_len).  row_ends is device data, so no host check
// can bound it.  Unclamped, an oversized row reads past its page table, and
// under PTMODE 2 past s_pt -- which stays inside LDS and so returns garbage
// rather than faulting -- and past the logits row.  row_cap is the narrower of
// the logits and page-table widths, not their row strides: a view's columns
// past its width belong to someone else.  The paired logits kernel bounds its
// write by the same widths, and the two must agree: a row binned there but
// skipped here is never zeroed.
__device__ __forceinline__ uint32_t row_len_of(int32_t row_end, uint32_t row_cap) {
  const uint32_t rl_u = row_end > 0 ? (uint32_t)row_end : 0u;
  return rl_u < row_cap ? rl_u : row_cap;
}

// topk_from_logits's row histogram, one launch ahead of the k_scatter that
// reads and resets it.  Rows k_scatter emits whole (row_len <= TOPK) never
// reach that reset, so they are not binned.
__global__ __launch_bounds__(BS) void k_hist(
    const float* __restrict__ logits,
    const int32_t* __restrict__ row_ends,
    uint32_t* __restrict__ ghist,
    int64_t lg_stride,
    uint32_t row_cap,
    uint32_t G,
    uint32_t hcopies) {
  __shared__ uint32_t s_hist[HIST_BINS];
  const uint32_t row = blockIdx.y;
  const uint32_t g = blockIdx.x;
  const uint32_t row_len = row_len_of(row_ends[row], row_cap);
  if (row_len <= TOPK) {
    return;
  }
  for (uint32_t i = threadIdx.x; i < HIST_BINS; i += BS) {
    s_hist[i] = 0u;
  }
  __syncthreads();
  scan_slice(logits + (int64_t)row * lg_stride, slice_of(row_len, g, G), [&](float v, uint32_t) {
    hist_add_agg(s_hist, order_key16(v) >> LOW_BITS);
  });
  __syncthreads();
  flush_hist(s_hist, ghist + ((size_t)row * hcopies + g % hcopies) * GH_STRIDE);
}

// Scan this block's slice against key_thr on order_key16 >> key_shift: keys
// above it are winners, emitted through the page table, keys equal to it are
// candidates, appended to the row's cand_idx / cand_val.  The caller zeroes
// s_wcnt / s_ccnt behind a barrier first.
template <typename SlotFn>
__device__ __forceinline__ void scatter_slice(
    const float* __restrict__ in,
    Slice sl,
    uint32_t key_shift,
    uint32_t key_thr,
    SlotFn SLOT,
    int32_t* __restrict__ rc,
    int32_t* __restrict__ o,
    int32_t* __restrict__ ci,
    float* __restrict__ cv,
    uint32_t cap,
    int32_t* __restrict__ s_wbuf,
    int32_t* __restrict__ s_cidx,
    float* __restrict__ s_cval,
    uint32_t* s_wcnt,
    uint32_t* s_ccnt,
    int32_t* s_wbase,
    int32_t* s_cbase) {
  const uint32_t tx = threadIdx.x;
  scan_slice(in, sl, [&](float v, uint32_t gi) {
    const uint32_t kb = order_key16(v) >> key_shift;
    if (kb > key_thr) {
      // Winner outright: monotonicity of order_key16 guarantees it beats
      // every element of the threshold bin.
      const uint32_t p = atomicAdd(s_wcnt, 1u);
      if (p < STAGE) {
        s_wbuf[p] = (int32_t)gi;
      } else {
        const unsigned long long old = atomicAdd((unsigned long long*)rc, 1ull);
        const uint32_t q = (uint32_t)old;
        // The threshold guarantees q < TopK; the bound is belt-and-braces
        // so that no reachable state can scribble past the output row.
        if (q < TOPK) {
          o[q] = SLOT(gi);
        }
      }
    } else if (kb == key_thr) {
      const uint32_t p = atomicAdd(s_ccnt, 1u);
      if (p < STAGE) {
        s_cidx[p] = (int32_t)gi;
        s_cval[p] = v;
      } else {
        const unsigned long long old = atomicAdd((unsigned long long*)rc, 1ull << 32);
        const uint32_t q = (uint32_t)(old >> 32);
        if (q < cap) {
          __hip_atomic_store(&ci[q], SLOT(gi), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
          __hip_atomic_store(&cv[q], v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
      }
    }
  });

  __syncthreads();

  const uint32_t wn = *s_wcnt < STAGE ? *s_wcnt : STAGE;
  const uint32_t cn = *s_ccnt < STAGE ? *s_ccnt : STAGE;

  // Issue the page-table gathers first: they do not depend on the base this
  // block is about to reserve, so they overlap the atomic's round trip.
  constexpr uint32_t PERT = (STAGE + BS - 1u) / BS;
  int32_t wslot[PERT], cslot[PERT];
  float cvalr[PERT];
#pragma unroll
  for (uint32_t u = 0; u < PERT; ++u) {
    const uint32_t i = tx + u * BS;
    if (i < wn) {
      wslot[u] = SLOT((uint32_t)s_wbuf[i]);
    }
    if (i < cn) {
      cslot[u] = SLOT((uint32_t)s_cidx[i]);
      cvalr[u] = s_cval[i];
    }
  }

  // One thread reserves this block's span in both output streams with a single
  // packed atomic, so the two counters cannot be observed out of step.
  if (tx == 0) {
    const unsigned long long pack = ((unsigned long long)cn << 32) | (unsigned long long)wn;
    const unsigned long long old = atomicAdd((unsigned long long*)rc, pack);
    *s_wbase = (int32_t)(uint32_t)old;
    *s_cbase = (int32_t)(uint32_t)(old >> 32);
  }
  __syncthreads();

#pragma unroll
  for (uint32_t u = 0; u < PERT; ++u) {
    const uint32_t i = tx + u * BS;
    if (i < wn) {
      const uint32_t p = (uint32_t)*s_wbase + i;
      if (p < TOPK) {
        o[p] = wslot[u];
      }
    }
    if (i < cn) {
      const uint32_t q = (uint32_t)*s_cbase + i;
      if (q < cap) {
        // A split row's last block reads them in the same launch.
        __hip_atomic_store(&ci[q], cslot[u], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(&cv[q], cvalr[u], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      }
    }
  }
}

// The page-table lookup of a position in this block's slice.  PTMODE is a
// template parameter and not a runtime flag for the same reason IN_LDS is in
// refine_core: a runtime select would emit both forms.
template <int PTMODE>
struct SlotOf {
  const int32_t* s_pt;
  const int32_t* pt;
  uint32_t pt_base, page_bits, page_mask;
  __device__ __forceinline__ int32_t operator()(uint32_t p) const {
    if constexpr (PTMODE == 2) {
      return (s_pt[(p >> page_bits) - pt_base] << page_bits) | (int32_t)(p & page_mask);
    } else {
      return slot_of(pt, p, page_bits, page_mask);
    }
  }
};

// K2a: the threshold from the row histogram, then the scatter: winners to the
// output, the threshold bin's keys to cand_idx / cand_val for k_refine.  A
// threshold bin over REF_CAP keys would leave that refinement streaming them
// from global in one block, hundreds of us on clustered rows, so such a row is
// only counted here (see SUB_BITS); k_refine scans it on the finer threshold.
// No block of either launch waits for another to start.
template <int PTMODE>
__global__ __launch_bounds__(BS) void k_scatter(
    const float* __restrict__ logits,
    const int32_t* __restrict__ row_ends,
    const int32_t* __restrict__ page_table,
    int32_t* __restrict__ out,
    uint32_t* __restrict__ ghist,
    int32_t* __restrict__ cursor,
    int32_t* __restrict__ cand_idx,
    float* __restrict__ cand_val,
    int64_t lg_stride,
    int64_t pt_stride,
    uint32_t row_cap,
    uint32_t page_bits,
    uint32_t page_mask,
    uint32_t cap,
    uint32_t G,
    uint32_t hcopies) {
  // The flat histogram, then the staging buffers.
  __shared__ union {
    uint32_t hist[HIST_BINS];
    struct {
      int32_t wbuf[STAGE];
      int32_t cidx[STAGE];
      float cval[STAGE];
    } stage;
  } s_pool;
  __shared__ uint32_t s_grp[NWAVE];  // cross-wave scan fixup (see find_thr)
  __shared__ uint32_t s_thr, s_above;
  // Per-block staging.  Without it every emitted element would need its own
  // returning atomic on the row's single cursor.
  __shared__ uint32_t s_wcnt, s_ccnt;
  __shared__ int32_t s_wbase, s_cbase;
  __shared__ int32_t s_pt[PTMODE == 2 ? PT_WIN : 1];
  __shared__ uint32_t s_sub[SUB_BINS];
  uint32_t* const s_hist = s_pool.hist;

  const uint32_t row = blockIdx.y;
  const uint32_t g = blockIdx.x;
  const uint32_t tx = threadIdx.x;

  const int32_t rl_s = row_ends[row];
  // A row's histogram is hcopies histograms its writers spread their atomics
  // over; every read sums them.
  const uint32_t* const crs_ptr =
      (const uint32_t*)ghist + (size_t)row * GH_STRIDE * hcopies + GH_CRS_OFF + (tx & (WAVE - 1u));
  // Issued before row_ends comes back: the address depends only on blockIdx.
  // Later would serialise row_ends -> coarse bins -> fine group.
  uint32_t pre_crs = 0u;
  for (uint32_t c = 0; c < hcopies; ++c) {
    pre_crs += crs_ptr[c * GH_STRIDE];
  }
  const uint32_t row_len = row_len_of(rl_s, row_cap);
  const int32_t* __restrict__ pt = page_table + (int64_t)row * pt_stride;
  int32_t* __restrict__ o = out + (size_t)row * TOPK;
  if (row_len <= TOPK) {
    // Rows short enough to need no selection: this kernel is their only
    // writer, so it emits the whole row here.
    for (uint32_t i = g * BS + tx; i < TOPK; i += G * BS) {
      o[i] = i < row_len ? slot_of(pt, i, page_bits, page_mask) : -1;
    }
    return;
  }

  int32_t* __restrict__ rc = cursor + (size_t)row * RC_STRIDE;

  // Issued first: independent of everything else, so the page-table staging
  // rides along under the threshold search below.
  const Slice sl = slice_of(row_len, g, G);
  // First page-table entry this block can possibly touch.  Every position it
  // emits is inside its own slice, so the window is [pt_base, pt_base+npt).
  const uint32_t pt_base = (PTMODE == 2) ? (sl.start >> page_bits) : 0u;
  if constexpr (PTMODE == 2) {
    stage_pt_window(s_pt, pt, sl, pt_base, page_bits);
  }

  const float* __restrict__ in = logits + (int64_t)row * lg_stride;
  const uint32_t* __restrict__ gh = ghist + (size_t)row * GH_STRIDE * hcopies;
  // Its two dependent loads overlap the page-table window staging above.
  // Needs neither LDS nor a barrier.
  const Thr th = find_thr_hier_impl(gh, hcopies, TOPK, pre_crs, row_len);
  // The flat histogram is the fallback only.  Block-uniform.
  const bool need_flat = (th.bin == HIER_BAD);

  if (need_flat) {
    for (uint32_t i = tx; i < HIST_BINS; i += BS) {
      uint32_t n = 0u;
      for (uint32_t c = 0; c < hcopies; ++c) {
        n += gh[c * GH_STRIDE + i];
      }
      s_hist[i] = n;
    }
  }
  if (tx == 0) {
    s_thr = 0;
    s_above = 0;
    s_wcnt = 0;
    s_ccnt = 0;
  }
  __syncthreads();

  uint32_t thr_count = th.count;
  if (need_flat) {
    find_thr<HIST_BINS>(s_hist, s_grp, TOPK, &s_thr, &s_above);
    // Before the barrier: the scan's staging reuses s_hist.
    thr_count = s_hist[s_thr];
    __syncthreads();
  }
  const uint32_t thr = need_flat ? s_thr : th.bin;

  if (thr_count > REF_CAP) {
    // Every block of the row reads the same histogram, so all of them take
    // this branch.
    for (uint32_t i = tx; i < SUB_BINS; i += BS) {
      s_sub[i] = 0u;
    }
    __syncthreads();
    scan_slice(in, sl, [&](float v, uint32_t) {
      const uint32_t k = order_key16(v);
      if ((k >> LOW_BITS) == thr) {
        atomicAdd(&s_sub[(k >> SUB_SHIFT) & (SUB_BINS - 1u)], 1u);
      }
    });
    __syncthreads();
    if (tx < SUB_BINS && s_sub[tx] != 0u) {
      atomicAdd((uint32_t*)&rc[RC_SUB + tx], s_sub[tx]);
    }
    if (g == 0u && tx == 0u) {
      rc[RC_THR] = (int32_t)(thr + 1u);
      rc[RC_ABOVE] = (int32_t)(need_flat ? s_above : th.above);
    }
    return;
  }

  scatter_slice(
      in,
      sl,
      LOW_BITS,
      thr,
      SlotOf<PTMODE>{s_pt, pt, pt_base, page_bits, page_mask},
      rc,
      o,
      cand_idx + (size_t)row * cap,
      cand_val + (size_t)row * cap,
      cap,
      s_pool.stage.wbuf,
      s_pool.stage.cidx,
      s_pool.stage.cval,
      &s_wcnt,
      &s_ccnt,
      &s_wbase,
      &s_cbase);
}

// K2b, one launch after k_scatter, whose boundary completes every row's
// candidates: a scattered row is refined here, its small exact rank spread over
// the row's blocks; a counted row is scanned on its finer threshold first and
// refined by its last block to arrive.  Either way the last block of the row
// out resets its counters; every block zeroes a share of its histogram.
template <int PTMODE>
__global__ __launch_bounds__(BS) void k_refine(
    const float* __restrict__ logits,
    const int32_t* __restrict__ row_ends,
    const int32_t* __restrict__ page_table,
    int32_t* __restrict__ out,
    uint32_t* __restrict__ ghist,
    int32_t* __restrict__ cursor,
    int32_t* __restrict__ cand_idx,
    float* __restrict__ cand_val,
    int64_t lg_stride,
    int64_t pt_stride,
    uint32_t row_cap,
    uint32_t page_bits,
    uint32_t page_mask,
    uint32_t cap,
    uint32_t G,
    uint32_t hcopies) {
  // The staging buffers, then the refinement's keys and slots.  s_radix stays
  // separate -- it is live at the same time as the keys.
  __shared__ union {
    struct {
      int32_t wbuf[STAGE];
      int32_t cidx[STAGE];
      float cval[STAGE];
    } stage;
    struct {
      uint32_t key[REF_CAP];
      int32_t slot[REF_CAP];
    } ref;
  } s_pool;
  __shared__ uint32_t s_radix[RADIX];
  __shared__ uint32_t s_grp[NWAVE];
  __shared__ uint32_t s_thr, s_above;
  __shared__ uint32_t s_wcnt, s_ccnt;
  __shared__ int32_t s_wbase, s_cbase;
  __shared__ int32_t s_pt[PTMODE == 2 ? PT_WIN : 1];
  __shared__ uint32_t s_emit;
  __shared__ uint32_t s_last;

  const uint32_t row = blockIdx.y;
  const uint32_t g = blockIdx.x;
  const uint32_t tx = threadIdx.x;
  const uint32_t row_len = row_len_of(row_ends[row], row_cap);
  if (row_len <= TOPK) {
    return;
  }
  int32_t* __restrict__ rc = cursor + (size_t)row * RC_STRIDE;
  int32_t* __restrict__ o = out + (size_t)row * TOPK;
  int32_t* __restrict__ ci = cand_idx + (size_t)row * cap;
  float* __restrict__ cv = cand_val + (size_t)row * cap;
  const uint32_t split_flag = (uint32_t)rc[RC_THR];

  static_assert(GH_STRIDE % 4u == 0u, "vectorised reset needs 4 | stride");
  uint4* __restrict__ ghw4 = (uint4*)(ghist + (size_t)row * GH_STRIDE * hcopies);
  for (uint32_t i = g * BS + tx; i < GH_STRIDE * hcopies / 4u; i += G * BS) {
    ghw4[i] = make_uint4(0u, 0u, 0u, 0u);
  }

  if (split_flag == 0u) {
    // The candidate prefetch is issued alongside the cursor reads rather than
    // behind them.  In bounds (cap >= TOPK >= BS); entries at or past n are
    // discarded.
    const int32_t pre_slot = ci[tx];
    const float pre_val = cv[tx];
    if (tx == 0) {
      s_above = (uint32_t)rc[RC_WIN];
      s_last = (uint32_t)rc[RC_CAND];
    }
    __syncthreads();
    const uint32_t above = s_above;
    const uint32_t nraw = s_last;
    if (tx == 0) {
      // Departure: whoever reads the counters last resets them.
      const uint32_t d = atomicAdd((uint32_t*)&rc[RC_DEP], 1u);
      if (d + 1u == G) {
        rc[RC_WIN] = 0;
        rc[RC_CAND] = 0;
        rc[RC_DEP] = 0;
      }
    }
    const uint32_t n = nraw > cap ? cap : nraw;
    const uint32_t remain = above < TOPK ? TOPK - above : 0u;
    // Only the exact rank is spread over the row's blocks; the radix rounds
    // emit through one block's cursor.
    if (!(n <= RANK_CAP && remain != 0u && n > remain) && g != 0u) {
      return;
    }
    refine_row<true>(
        row,
        above,
        nraw,
        cap,
        cand_idx,
        cand_val,
        o,
        s_radix,
        s_grp,
        s_pool.ref.key,
        s_pool.ref.slot,
        &s_thr,
        &s_above,
        &s_emit,
        pre_slot,
        pre_val,
        g,
        G);
    return;
  }

  const Slice sl = slice_of(row_len, g, G);
  const int32_t* __restrict__ pt = page_table + (int64_t)row * pt_stride;
  const uint32_t pt_base = (PTMODE == 2) ? (sl.start >> page_bits) : 0u;
  if constexpr (PTMODE == 2) {
    stage_pt_window(s_pt, pt, sl, pt_base, page_bits);
  }
  // The sub-bin holding the (TOPK - above)-th key of the bin from the top.
  const uint32_t lane = tx & (WAVE - 1u);
  const uint32_t c = lane < SUB_BINS ? (uint32_t)rc[RC_SUB + lane] : 0u;
  const uint32_t s = wave_suffix_sum(c);
  uint32_t sn = __shfl_down(s, 1, WAVE);
  if (lane == WAVE - 1u) {
    sn = 0u;
  }
  const uint32_t want = TOPK - (uint32_t)rc[RC_ABOVE];
  const uint64_t b = __ballot(s >= want && sn < want);
  const uint32_t sub_thr = b ? (uint32_t)(__ffsll((unsigned long long)b) - 1) : 0u;
  if (tx == 0) {
    s_wcnt = 0;
    s_ccnt = 0;
  }
  __syncthreads();

  scatter_slice(
      logits + (int64_t)row * lg_stride,
      sl,
      SUB_SHIFT,
      ((split_flag - 1u) << SUB_BITS) | sub_thr,
      SlotOf<PTMODE>{s_pt, pt, pt_base, page_bits, page_mask},
      rc,
      o,
      ci,
      cv,
      cap,
      s_pool.stage.wbuf,
      s_pool.stage.cidx,
      s_pool.stage.cval,
      &s_wcnt,
      &s_ccnt,
      &s_wbase,
      &s_cbase);

  // Release, the cheap way: the candidate stores are already write-through to
  // a coherent point, so waiting for them to retire is enough -- no
  // __threadfence().
  __builtin_amdgcn_s_waitcnt(/*vmcnt(0)*/ 0x0f70);
  __syncthreads();
  if (tx == 0) {
    const uint32_t old = __hip_atomic_fetch_add((uint32_t*)&rc[RC_ARR], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    s_last = (old + 1u == G) ? 1u : 0u;
  }
  __syncthreads();
  if (!s_last) {
    return;
  }

  // ACQUIRE side of the handshake: the cursor reads below are agent-scope
  // atomics, so no fence of our own.
  const uint32_t above = (uint32_t)__hip_atomic_load(&rc[RC_WIN], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  const uint32_t nraw = (uint32_t)__hip_atomic_load(&rc[RC_CAND], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  const int32_t pre_slot = ld_idx(&ci[tx]);
  const float pre_val = ld_val(&cv[tx]);
  __syncthreads();  // every thread has read them before they are cleared
  if (tx == 0) {
    rc[RC_WIN] = 0;
    rc[RC_CAND] = 0;
    rc[RC_ARR] = 0;
    // Every block of the row read these before it arrived.
    rc[RC_THR] = 0;
    rc[RC_ABOVE] = 0;
    int4* const sub4 = reinterpret_cast<int4*>(rc + RC_SUB);
    for (uint32_t i = 0; i < SUB_BINS / 4u; ++i) {
      sub4[i] = make_int4(0, 0, 0, 0);
    }
  }
  refine_row<false>(
      row,
      above,
      nraw,
      cap,
      cand_idx,
      cand_val,
      o,
      s_radix,
      s_grp,
      s_pool.ref.key,
      s_pool.ref.slot,
      &s_thr,
      &s_above,
      &s_emit,
      pre_slot,
      pre_val,
      0u,
      1u);
}

}  // namespace dsa_gfx950::topk

/// The checked arguments of one k_scatter launch.
struct ScatterLaunch {
  dim3 grid;
  hipStream_t stream;
  int64_t lg_stride, pt_stride;
  uint32_t row_cap, page_bits, page_mask, cap, G, hcopies;
  bool use_pt_window;

  /// PTMODE 2 stages a per-block page-table window in LDS.  Page tables too
  /// wide for that fixed window use the numerically identical PTMODE 0
  /// global-gather specialization instead.
  static ScatterLaunch prepare(
      const tvm::ffi::TensorView logits,
      const tvm::ffi::TensorView row_ends,
      const tvm::ffi::TensorView page_table,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView ghist,
      const tvm::ffi::TensorView cursor,
      const tvm::ffi::TensorView cand_idx,
      const tvm::ffi::TensorView cand_val,
      int64_t g_per_row,
      int64_t page_size) {
    using namespace host;
    namespace impl = dsa_gfx950::topk;

    const int64_t R = logits.size(0);
    const int64_t L = logits.stride(0);
    const int64_t PTS = page_table.stride(0);
    RuntimeCheck(cand_idx.dim() == 2, "cand_idx must be [>=rows, cap]");
    const int64_t cap = cand_idx.size(1);
    RuntimeCheck(g_per_row >= 1 && g_per_row <= 65535, "g_per_row must be in [1, 65535], got ", g_per_row);
    const uint32_t G = static_cast<uint32_t>(g_per_row);
    // page_size must be 1 or a power of two; both give the identical mapping.
    uint32_t PB = 0;
    for (int64_t ps = page_size; ps > 1; ps >>= 1) {
      ++PB;
    }
    const uint32_t PM = (page_size > 1) ? static_cast<uint32_t>(page_size - 1) : 0u;
    RuntimeCheck(
        (page_size & (page_size - 1)) == 0 && page_size >= 1, "page_size must be a power of two, got ", page_size);

    // The histogram width is a compile-time property of the kernel.  Getting
    // it wrong on the host silently walks off the end of ghist and corrupts
    // the buffers next to it, which is exactly what happened once already.
    // A row may hold several histograms (writers spread their atomics over
    // them); the kernel sums them.
    RuntimeCheck(
        ghist.dim() == 2 && ghist.size(0) == R && ghist.size(1) % static_cast<int64_t>(impl::GH_STRIDE) == 0 &&
            ghist.size(1) > 0 && ghist.is_contiguous(),
        "ghist must be a contiguous [rows, k * ",
        impl::GH_STRIDE,
        "]");
    const int64_t hcopies = ghist.size(1) / static_cast<int64_t>(impl::GH_STRIDE);
    // TOPK is compiled in and every row write is `out + row * TOPK`, so a
    // narrower or shorter `out` overruns each row in turn.  The rest of these
    // bound the tensors the kernel indexes by blockIdx.y or by `cap`; each one
    // holds today only because fused_decode.py happens to allocate it that way.
    RuntimeCheck(
        out.dim() == 2 && out.size(0) >= R && out.size(1) == static_cast<int64_t>(impl::TOPK) && out.is_contiguous(),
        "out must be a contiguous [>=rows, ",
        impl::TOPK,
        "], got a ",
        out.dim(),
        "-D tensor");
    RuntimeCheck(
        is_type<int32_t>(row_ends.dtype()) && row_ends.is_contiguous() && row_ends.numel() >= R,
        "row_ends must be a contiguous int32 tensor with one entry per row");
    RuntimeCheck(
        page_table.dim() == 2 && page_table.size(0) >= R && page_table.stride(1) == 1,
        "page_table must be [>=rows, width] with unit-stride rows");
    // Candidate row r is at r * cap in both buffers.
    RuntimeCheck(
        cand_idx.size(0) >= R && cand_idx.is_contiguous() && cand_val.dim() == 2 && cand_val.size(0) >= R &&
            cand_val.size(1) >= cap && cand_val.is_contiguous(),
        "cand_idx and cand_val must be contiguous, one row per row, cand_val at least as wide as cand_idx (",
        cap,
        ")");
    // scan_slice loads a 16B-aligned row as float4 and any other a float at a time.
    RuntimeCheck(logits.dim() == 2 && logits.stride(1) == 1, "logits must be [rows, width] with unit-stride rows");
    // The cursor carries the same zero-in/zero-out invariant as ghist.
    RuntimeCheck(
        cursor.numel() == R * static_cast<int64_t>(impl::RC_STRIDE) && cursor.is_contiguous(),
        "cursor must be a contiguous [rows, ",
        impl::RC_STRIDE,
        "], got ",
        cursor.numel(),
        " elements for ",
        R,
        " rows");
    // A row's keys end at the narrower view, whatever the row strides.
    const int64_t row_cap = std::min<int64_t>(logits.size(1), page_table.size(1) << PB);
    // A row's threshold bin may hold all its keys, and candidates past cap are dropped.
    RuntimeCheck(
        cap >= static_cast<int64_t>(impl::TOPK) && cap >= row_cap,
        "candidate capacity must be >= TopK and >= the row width ",
        row_cap,
        ", got ",
        cap);
    // Every pointer below is a static_cast, which validates nothing -- unlike
    // the data_ptr<T>() these replaced. page_table is the one a caller supplies.
    RuntimeCheck(
        is_type<fp32_t>(logits.dtype()) && is_type<int32_t>(out.dtype()) && is_type<int32_t>(page_table.dtype()) &&
            is_type<int32_t>(ghist.dtype()) && is_type<int32_t>(cursor.dtype()) && is_type<int32_t>(cand_idx.dtype()) &&
            is_type<fp32_t>(cand_val.dtype()),
        "logits/cand_val must be fp32 and out/page_table/ghist/cursor/cand_idx int32");
    const DLDevice dev = logits.device();
    RuntimeCheck(
        dev.device_type == kDLCUDA || dev.device_type == kDLROCM, "topk_transform operands must reside on a GPU");
    auto same_dev = [&](const tvm::ffi::TensorView& t) {
      const DLDevice td = t.device();
      return td.device_type == dev.device_type && td.device_id == dev.device_id;
    };
    RuntimeCheck(
        same_dev(row_ends) && same_dev(page_table) && same_dev(out) && same_dev(ghist) && same_dev(cursor) &&
            same_dev(cand_idx) && same_dev(cand_val),
        "all topk_transform operands must be on the same GPU device as logits");
    RuntimeCheck(
        (reinterpret_cast<uintptr_t>(ghist.data_ptr()) % 16 == 0) &&
            (reinterpret_cast<uintptr_t>(cursor.data_ptr()) % 16 == 0),
        "ghist and cursor must be 16-byte aligned");

    // PTMODE 2 is faster when its per-block page-table slice fits in LDS.  The
    // page-table width is a static graph property while row_ends is replay-time
    // data, so use the width as the conservative upper bound.  PTMODE 0 has no
    // page-table-width limit.
    const int64_t PTC = page_table.size(1);
    const bool use_pt_window =
        (PTC + static_cast<int64_t>(G) - 1) / static_cast<int64_t>(G) + 2 <= static_cast<int64_t>(impl::PT_WIN);

    return ScatterLaunch{
        dim3(static_cast<unsigned>(G), static_cast<unsigned>(R), 1),
        LaunchKernel::resolve_device(logits.device()),
        L,
        PTS,
        static_cast<uint32_t>(row_cap),
        PB,
        PM,
        static_cast<uint32_t>(cap),
        G,
        static_cast<uint32_t>(hcopies),
        use_pt_window};
  }
};

#define SGL_DSA_SCATTER_ARGS                                                                                           \
  s.grid, dim3(dsa_gfx950::topk::BS, 1, 1), 0, s.stream, static_cast<fp32_t*>(logits.data_ptr()),                      \
      static_cast<int32_t*>(row_ends.data_ptr()), static_cast<int32_t*>(page_table.data_ptr()),                        \
      static_cast<int32_t*>(out.data_ptr()), static_cast<uint32_t*>(ghist.data_ptr()),                                 \
      static_cast<int32_t*>(cursor.data_ptr()), static_cast<int32_t*>(cand_idx.data_ptr()),                            \
      static_cast<fp32_t*>(cand_val.data_ptr()), s.lg_stride, s.pt_stride, s.row_cap, s.page_bits, s.page_mask, s.cap, \
      s.G, s.hcopies

/// The selection from the row histograms in ghist: k_scatter, then k_refine.
inline void launch_select(
    const ScatterLaunch& s,
    const tvm::ffi::TensorView logits,
    const tvm::ffi::TensorView row_ends,
    const tvm::ffi::TensorView page_table,
    const tvm::ffi::TensorView out,
    const tvm::ffi::TensorView ghist,
    const tvm::ffi::TensorView cursor,
    const tvm::ffi::TensorView cand_idx,
    const tvm::ffi::TensorView cand_val) {
  namespace impl = dsa_gfx950::topk;
  if (s.use_pt_window) {
    hipLaunchKernelGGL((impl::k_scatter<2>), SGL_DSA_SCATTER_ARGS);
    hipLaunchKernelGGL((impl::k_refine<2>), SGL_DSA_SCATTER_ARGS);
  } else {
    hipLaunchKernelGGL((impl::k_scatter<0>), SGL_DSA_SCATTER_ARGS);
    hipLaunchKernelGGL((impl::k_refine<0>), SGL_DSA_SCATTER_ARGS);
  }
}

struct TopKTransformKernel {
  /// The top-k of paged_mqa_logits.cuh's logits, from the histogram it built.
  static void
  run(const tvm::ffi::TensorView logits,
      const tvm::ffi::TensorView row_ends,
      const tvm::ffi::TensorView page_table,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView ghist,
      const tvm::ffi::TensorView cursor,
      const tvm::ffi::TensorView cand_idx,
      const tvm::ffi::TensorView cand_val,
      int64_t g_per_row,
      int64_t page_size) {
    using namespace host;
    const ScatterLaunch s = ScatterLaunch::prepare(
        logits, row_ends, page_table, out, ghist, cursor, cand_idx, cand_val, g_per_row, page_size);
    launch_select(s, logits, row_ends, page_table, out, ghist, cursor, cand_idx, cand_val);
    RuntimeDeviceCheck();
  }
};

struct TopKFromLogitsKernel {
  /// The top-k of any [rows, width] fp32 logits: their row histograms, then
  /// the selection from them.
  static void
  run(const tvm::ffi::TensorView logits,
      const tvm::ffi::TensorView row_ends,
      const tvm::ffi::TensorView page_table,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView ghist,
      const tvm::ffi::TensorView cursor,
      const tvm::ffi::TensorView cand_idx,
      const tvm::ffi::TensorView cand_val,
      int64_t g_per_row,
      int64_t page_size) {
    using namespace host;
    namespace impl = dsa_gfx950::topk;
    const ScatterLaunch s = ScatterLaunch::prepare(
        logits, row_ends, page_table, out, ghist, cursor, cand_idx, cand_val, g_per_row, page_size);
    hipLaunchKernelGGL(
        impl::k_hist,
        s.grid,
        dim3(impl::BS, 1, 1),
        0,
        s.stream,
        static_cast<fp32_t*>(logits.data_ptr()),
        static_cast<int32_t*>(row_ends.data_ptr()),
        static_cast<uint32_t*>(ghist.data_ptr()),
        s.lg_stride,
        s.row_cap,
        s.G,
        s.hcopies);
    launch_select(s, logits, row_ends, page_table, out, ghist, cursor, cand_idx, cand_val);
    RuntimeDeviceCheck();
  }
};
#undef SGL_DSA_SCATTER_ARGS

struct TopKHistStride {
  /// Row stride of the ghist workspace = fine bins + the coarse summary.
  /// The workspace MUST be sized on this, not on the fine bin count: getting it
  /// wrong walks off the end of ghist into whatever is allocated next.
  static auto run() -> int64_t {
    return static_cast<int64_t>(dsa_gfx950::topk::GH_STRIDE);
  }
};

}  // namespace sglang
