// Top-k over the candidate slab of the prefill DSA indexer: one CTA per row, at most 12288
// fp32 candidates (all >= the row's sampled threshold T) -> k key indices, unordered.
//
// Selection key: y = score - T >= 0, rounded toward -inf to fp16 (`cvt.rz` equals `cvt.rm` for
// y >= 0); the high 10 or 11 bits of the 15-bit magnitude index a 1024- or 2048-bin histogram of
// 32-bit counters (merging `red.add 1` atomics with a junk bin for tail lanes). A block prefix
// from the top finds the bin holding rank k; a second pass emits every element of the higher bins
// and collects the rank-k bin into a 256-slot tie buffer, ranked by exact fp32 score (any copies
// of the k-th value): up to 64 ties with one warp ballot per tie, more with a CTA radix select.
//
// Layout: a scores slab plus an index slab. Three 2048-element (8 KB) shared-memory TMA stages
// (24 KB total -> 6 CTAs/SM for all k) keep rows of up to 6144 candidates fully resident with a
// compact 8 KB speculative stage-0 copy; longer rows (up to 12288) and T = -inf rows stream
// through the same 3-stage ring.
//
// NaN scores are excluded by construction (the indexer emits finite logits >= T). Rows with
// `count <= k` emit every index. A pivot bin wider than the tie buffer (wide exact ties, e.g. a
// zero-gate row whose scores are all 0) selects the row again by exact score from global memory.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include "topk_candidates_common.cuh"
#include <algorithm>
#include <climits>
#include <cstdint>

namespace sglang {

namespace device::ptx {

// Two fp32 -> packed f16x2 (`hi` in the upper half), rounding toward zero.
SGL_DEVICE uint32_t cvt_rz_f16x2(float hi, float lo) {
  uint32_t d;
  asm("cvt.rz.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}

// Per-half 0xFFFF / 0x0000 mask of `a >= b` on packed f16x2.
SGL_DEVICE uint32_t set_ge_f16x2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("set.ge.u32.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

}  // namespace device::ptx

struct TopKCandidatesFP32Params {
  const float* __restrict__ scores;     // [rows, cap]
  const int32_t* __restrict__ indices;  // [rows, cap]
  const int32_t* __restrict__ count;
  const float* __restrict__ thr;
  const int32_t* __restrict__ out_offsets;  // nullable: added to every emitted index
  int32_t* __restrict__ out;
  int64_t scores_stride;
  int64_t indices_stride;
  int64_t out_stride;
  uint32_t cap;  // slab width: a row's count past it is clipped (the indexer keeps counting on overflow)
};

// The fp32 candidate top-k of one row: one CTA of 256 threads per row, `run` is the kernel body.
// kTopK_ Selected elements per row (512 / 1024 / 2048).
template <uint32_t kTopK_, bool kDeterministic = false>
struct TopKCandidatesFP32Impl {
  static constexpr uint32_t kTopK = kTopK_;
  static constexpr uint32_t kBlockSize = 256;
  static constexpr uint32_t kNumWarps = kBlockSize / device::kWarpThreads;
  static constexpr uint32_t kMaxCands = 12288;
  static constexpr uint32_t kStageElems = 2048;  // 8 KB per stage, 8 elements (2 float4) per thread
  static constexpr uint32_t kNumStages = 3;      // 24 KB total -> resident up to 6144 candidates, 6 CTAs/SM
  static constexpr uint32_t kMaxStages = host::div_ceil(kMaxCands, kStageElems);
  static constexpr uint32_t kElemsPerThread = kStageElems / kBlockSize;  // 8
  static constexpr uint32_t kGroups = kElemsPerThread / 4;               // 2
  static constexpr uint32_t kBinShift = kTopK == 512 ? 5 : 4;
  static constexpr uint32_t kNumBins = 1u << (15 - kBinShift);
  static constexpr uint32_t kTieCap = 256;  // one tie per thread in radix_ties
  static_assert(kTopK == 512 || kTopK == 1024 || kTopK == 2048);
  static_assert(kBlockSize == 256);
  static_assert(kElemsPerThread == 8 && kGroups == 2);
  static_assert(kMaxCands < 0x10000);
  static_assert(kTieCap <= kBlockSize);

  struct Smem {
    union {
      alignas(16) uint32_t hist[kNumBins + 4];  // 32-bit counters + junk bin at kNumBins for invalid tail lanes
      struct {
        int32_t ids[kTopK];         // selected positions in the row
        uint64_t tie_key[kTieCap];  // (order key of the score) << 32 | ~id: higher key = taken first
      } sel;
    };
    uint32_t warp_sums[kNumWarps];
    uint32_t pivot_bin;
    uint32_t count_above;
    uint32_t emit_counter;  // packed (ties << 16 | above-pivot)
    float row_min;
    alignas(8) uint64_t full_bar[kNumStages];
    union alignas(128) {
      float data[kNumStages][kStageElems];  // 24 KB
      struct {                              // radix_ties / select_row scratch: data is dead after pass 2
        uint32_t hist[2][256];
        uint32_t match[3];  // bin, count above it, count in it
        uint32_t counter, eq_counter;
      } radix;
    };
  };
  static constexpr uint32_t kSmemBytes = sizeof(Smem);
  static constexpr uint32_t kOccupancy =
      std::min({228u * 1024u / (kSmemBytes + 1024u), 2048u / kBlockSize, 65536u / 40u / kBlockSize});
  static_assert(kOccupancy >= 6);

  Smem& smem;
  const uint32_t tx, warp_id, lane_id;
  const float* row;       // scores of this row
  uint32_t n;             // candidates, at most kMaxCands
  float thr;              // T; the row minimum on T = -inf rows
  uint32_t hi_x2, lo_x2;  // pass 2: fp16 codes of the pivot bin's upper and lower edges, twice

  // ---- per-element helpers -----------------------------------------------------------------

  SGL_DEVICE void codes_of(const device::AlignedVector<float, 4>& v, uint32_t& c01, uint32_t& c23) const {
    c01 = device::ptx::cvt_rz_f16x2(v[1] - thr, v[0] - thr);
    c23 = device::ptx::cvt_rz_f16x2(v[3] - thr, v[2] - thr);
  }

  SGL_DEVICE static uint32_t pack_hits4(uint32_t m01, uint32_t m23) {
    const auto flags = __byte_perm(m01, m23, 0x7531);
    return static_cast<uint32_t>(__dp4a(static_cast<int>(flags), static_cast<int>(0xF8FCFEFFu), 0));
  }

  SGL_DEVICE static uint32_t order_key(float score) {
    return topk_cands::fp32_order_key<kDeterministic, false>(score);
  }

  // ---- stages ------------------------------------------------------------------------------

  SGL_DEVICE uint32_t stage_len(uint32_t s) const {
    return min(n - s * kStageElems, kStageElems);
  }

  // Bulk-copy stage `s` into buffer `buf`. Single elected lane only.
  SGL_DEVICE void load_stage(uint32_t buf, uint32_t s) {
    const uint32_t bytes = (stage_len(s) * 4 + 15) / 16 * 16;
    device::ptx::mbar_arrive_expect_tx(&smem.full_bar[buf], bytes);
    device::ptx::cp_async_bulk_g2s(smem.data[buf], row + s * kStageElems, bytes, &smem.full_bar[buf]);
  }

  // Pass 1 over stage `s` resident in buffer `buf`: branchless full-stage fast path + junk-bin tail path.
  SGL_DEVICE void hist_stage(uint32_t buf, uint32_t s) {
    const uint32_t n_s = stage_len(s);
    constexpr uint32_t kMask = kNumBins - 1;
    if (n_s == kStageElems) {
#pragma unroll
      for (uint32_t g = 0; g < kGroups; ++g) {
        device::AlignedVector<float, 4> v;
        v.load(smem.data[buf], g * kBlockSize + tx);
        uint32_t c01, c23;
        codes_of(v, c01, c23);
        atomicAdd(&smem.hist[(c01 >> kBinShift) & kMask], 1u);
        atomicAdd(&smem.hist[(c01 >> (16 + kBinShift)) & kMask], 1u);
        atomicAdd(&smem.hist[(c23 >> kBinShift) & kMask], 1u);
        atomicAdd(&smem.hist[(c23 >> (16 + kBinShift)) & kMask], 1u);
      }
      return;
    }
#pragma unroll
    for (uint32_t g = 0; g < kGroups; ++g) {
      const uint32_t pos = 4 * (g * kBlockSize + tx);
      if (pos >= n_s) break;
      device::AlignedVector<float, 4> v;
      v.load(smem.data[buf], g * kBlockSize + tx);
      uint32_t c01, c23;
      codes_of(v, c01, c23);
      const uint32_t nv = min(n_s - pos, 4u);
      atomicAdd(&smem.hist[0u < nv ? ((c01 >> kBinShift) & kMask) : kNumBins], 1u);
      atomicAdd(&smem.hist[1u < nv ? ((c01 >> (16 + kBinShift)) & kMask) : kNumBins], 1u);
      atomicAdd(&smem.hist[2u < nv ? ((c23 >> kBinShift) & kMask) : kNumBins], 1u);
      atomicAdd(&smem.hist[3u < nv ? ((c23 >> (16 + kBinShift)) & kMask) : kNumBins], 1u);
    }
  }

  // Classify one stage `s` in `smem.data[buf]` into an 8-bit `gt` and 8-bit `eq` mask.
  SGL_DEVICE void classify_stage(uint32_t buf, uint32_t s, uint32_t& gt_out, uint32_t& eq_out) const {
    const uint32_t n_s = stage_len(s);
    const auto data = smem.data[buf];
    uint32_t gt_mask = 0, ge_mask = 0;
#pragma unroll
    for (uint32_t g = 0; g < kGroups; ++g) {
      const uint32_t pos = 4 * (g * kBlockSize + tx);
      if (pos >= n_s) break;
      device::AlignedVector<float, 4> v;
      v.load(data, g * kBlockSize + tx);
      uint32_t c01, c23;
      codes_of(v, c01, c23);
      const uint32_t gt = pack_hits4(device::ptx::set_ge_f16x2(c01, hi_x2), device::ptx::set_ge_f16x2(c23, hi_x2));
      const uint32_t ge = pack_hits4(device::ptx::set_ge_f16x2(c01, lo_x2), device::ptx::set_ge_f16x2(c23, lo_x2));
      const uint32_t valid = (1u << min(n_s - pos, 4u)) - 1u;
      gt_mask |= (gt & valid) << (4 * g);
      ge_mask |= (ge & valid) << (4 * g);
    }
    gt_out = gt_mask;
    eq_out = ge_mask & ~gt_mask;
  }

  // Emit all resident stages (1..3 stages in `smem.data[0..num_stages)`) with ONE `warp_reserve`.
  SGL_DEVICE void emit_resident(uint32_t num_stages) {
    uint32_t gt_all = 0, eq_all = 0;
#pragma unroll
    for (uint32_t s = 0; s < kNumStages; ++s) {
      if (s >= num_stages) break;
      uint32_t gt_s, eq_s;
      classify_stage(s, s, gt_s, eq_s);
      gt_all |= gt_s << (8 * s);
      eq_all |= eq_s << (8 * s);
    }
    const uint32_t before =
        topk_cands::warp_reserve(__popc(gt_all) | (__popc(eq_all) << 16), &smem.emit_counter, lane_id);
    uint32_t gt_slot = before & 0xFFFFu;
    uint32_t eq_slot = before >> 16;
#pragma unroll
    for (uint32_t s = 0; s < kNumStages; ++s) {
      if (s >= num_stages) break;
      const uint32_t gt_s = (gt_all >> (8 * s)) & 0xFFu;
      if (gt_s != 0) {
#pragma unroll
        for (uint32_t g = 0; g < kGroups; ++g) {
          const uint32_t nib = (gt_s >> (4 * g)) & 0xFu;
          if (nib == 0) continue;
          const uint32_t base = s * kStageElems + 4 * (g * kBlockSize + tx);
#pragma unroll
          for (uint32_t i = 0; i < 4; ++i) {
            const bool hit = (nib >> i) & 1u;
            if (hit) smem.sel.ids[gt_slot] = static_cast<int32_t>(base + i);
            gt_slot += hit ? 1u : 0u;
          }
        }
      }
    }
    for (; eq_all != 0; eq_all &= eq_all - 1, ++eq_slot) {
      const uint32_t bit = __ffs(eq_all) - 1;
      const uint32_t s = bit >> 3;
      const uint32_t e = bit & 7u;
      const uint32_t i = 4 * ((e >> 2) * kBlockSize + tx) + (e & 3u);
      const uint32_t id = s * kStageElems + i;
      if (eq_slot < kTieCap) smem.sel.tie_key[eq_slot] = (uint64_t{order_key(smem.data[s][i])} << 32) | ~id;
    }
  }

  // Emit one stage `s` in buffer `buf` (used for the non-resident > 6144 path).
  SGL_DEVICE void emit_stage(uint32_t buf, uint32_t s) {
    uint32_t gt_mask, eq_mask;
    classify_stage(buf, s, gt_mask, eq_mask);
    const uint32_t before =
        topk_cands::warp_reserve(__popc(gt_mask) | (__popc(eq_mask) << 16), &smem.emit_counter, lane_id);
    uint32_t gt_slot = before & 0xFFFFu;
    uint32_t eq_slot = before >> 16;
    const auto data = smem.data[buf];
#pragma unroll
    for (uint32_t g = 0; g < kGroups; ++g) {
      const uint32_t nib = (gt_mask >> (4 * g)) & 0xFu;
      if (nib == 0) continue;
      const uint32_t base = s * kStageElems + 4 * (g * kBlockSize + tx);
#pragma unroll
      for (uint32_t i = 0; i < 4; ++i) {
        const bool hit = (nib >> i) & 1u;
        if (hit) smem.sel.ids[gt_slot] = static_cast<int32_t>(base + i);
        gt_slot += hit ? 1u : 0u;
      }
    }
    for (; eq_mask != 0; eq_mask &= eq_mask - 1, ++eq_slot) {
      const uint32_t e = __ffs(eq_mask) - 1;
      const uint32_t i = 4 * ((e >> 2) * kBlockSize + tx) + (e & 3u);
      const uint32_t id = s * kStageElems + i;
      if (eq_slot < kTieCap) smem.sel.tie_key[eq_slot] = (uint64_t{order_key(data[i])} << 32) | ~id;
    }
  }

  // ---- selection ---------------------------------------------------------------------------

  SGL_DEVICE void find_pivot() {
    using vec_t = device::AlignedVector<uint32_t, 4>;
    constexpr uint32_t kVecsPerWarp = kNumBins / 4 / kNumWarps;
    constexpr uint32_t kChunks = kVecsPerWarp / 32;
    static_assert(kChunks == 1 || kChunks == 2);
    uint32_t local[kChunks], excl[kChunks], total[kChunks];
#pragma unroll
    for (uint32_t j = 0; j < kChunks; ++j) {
      vec_t h;
      h.load(smem.hist, warp_id * kVecsPerWarp + j * 32 + lane_id);
      local[j] = h[0] + h[1] + h[2] + h[3];
    }
    const uint32_t packed = local[0] | (kChunks > 1 ? (local[kChunks - 1] << 16) : 0u);
    const uint32_t inc = topk_cands::suffix_sum(packed);
    const uint32_t tot = __shfl_sync(device::warp::kFullMask, inc, 0);
    excl[0] = (inc - packed) & 0xFFFFu, total[0] = tot & 0xFFFFu;
    if constexpr (kChunks > 1) excl[1] = (inc - packed) >> 16, total[1] = tot >> 16;
    uint32_t warp_total = 0;
#pragma unroll
    for (uint32_t j = 0; j < kChunks; ++j) {
      warp_total += total[j];
    }
    if (lane_id == 0) smem.warp_sums[warp_id] = warp_total;
    __syncthreads();
    uint32_t above = 0;
#pragma unroll
    for (uint32_t w = 0; w < kNumWarps; ++w) {
      if (w > warp_id) above += smem.warp_sums[w];
    }
#pragma unroll
    for (int32_t j = kChunks - 1; j >= 0; --j) {
      const uint32_t a = above + excl[j];
      if (a < kTopK && kTopK <= a + local[j]) {
        vec_t h;
        const uint32_t vec = warp_id * kVecsPerWarp + j * 32 + lane_id;
        h.load(smem.hist, vec);
        uint32_t suffix = a;
#pragma unroll
        for (int32_t b = 3; b >= 0; --b) {
          if (suffix < kTopK && kTopK <= suffix + h[b]) {
            smem.pivot_bin = 4 * vec + static_cast<uint32_t>(b);
            smem.count_above = suffix;
          }
          suffix += h[b];
        }
      }
      above += total[j];
    }
    __syncthreads();
  }

  template <uint32_t kSlots>
  SGL_DEVICE void rank_ties(int32_t* ids, uint32_t num, uint32_t quota) {
    uint64_t held[kSlots];
#pragma unroll
    for (uint32_t s = 0; s < kSlots; ++s) {
      const uint32_t j = s * device::kWarpThreads + lane_id;
      held[s] = j < num ? smem.sel.tie_key[j] : 0;
    }
    constexpr uint32_t kTargets = host::div_ceil(kSlots * device::kWarpThreads, kNumWarps);
#pragma unroll
    for (uint32_t i = 0; i < kTargets; ++i) {
      const uint32_t t = i * kNumWarps + warp_id;
      if (t < num) {
        const uint64_t key = smem.sel.tie_key[t];
        uint32_t rank = 0;
#pragma unroll
        for (uint32_t s = 0; s < kSlots; ++s) {
          rank += __popc(__ballot_sync(device::warp::kFullMask, held[s] > key));
        }
        if (lane_id == 0 && rank < quota) ids[rank] = static_cast<int32_t>(~static_cast<uint32_t>(key));
      }
    }
  }

  SGL_DEVICE void radix_ties(int32_t* ids, uint32_t num, uint32_t quota) {
    auto& r = smem.radix;
    const uint64_t tie = tx < num ? smem.sel.tie_key[tx] : 0;
    const uint32_t key = static_cast<uint32_t>(tie >> 32);
    bool active = tx < num;
    uint32_t remain = quota, total = num;
    r.hist[0][tx] = 0;
    if (tx == 0) r.counter = 0, r.eq_counter = 0;
    __syncthreads();
#pragma unroll
    for (uint32_t round = 0; round < 4; ++round) {
      const uint32_t shift = 24 - 8 * round;
      const auto hist = r.hist[round % 2];
      if (active) atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
      r.hist[(round + 1) % 2][tx] = 0;
      __syncthreads();
      const uint32_t cnt = hist[tx];
      const uint32_t inc = topk_cands::prefix_sum(cnt);
      if (lane_id == device::kWarpThreads - 1) smem.warp_sums[warp_id] = inc;
      __syncthreads();
      uint32_t prefix = inc;
      for (uint32_t w = 0; w < warp_id; ++w) {
        prefix += smem.warp_sums[w];
      }
      const uint32_t above = total - prefix;
      if (above < remain && above + cnt >= remain) r.match[0] = tx, r.match[1] = above, r.match[2] = cnt;
      __syncthreads();
      const uint32_t bin = r.match[0];
      remain -= r.match[1];
      total = r.match[2];
      if (active) {
        const uint32_t b = (key >> shift) & 0xFFu;
        if (b > bin) ids[atomicAdd(&r.counter, 1u)] = static_cast<int32_t>(~static_cast<uint32_t>(tie));
        active = b == bin;
      }
    }
    if constexpr (kDeterministic) {
      const uint32_t inv_id = static_cast<uint32_t>(tie);
#pragma unroll 1
      for (uint32_t round = 0; round < 4 && total > remain; ++round) {
        const uint32_t shift = 24 - 8 * round;
        const auto hist = r.hist[round % 2];
        if (active) atomicAdd(&hist[(inv_id >> shift) & 0xFFu], 1u);
        r.hist[(round + 1) % 2][tx] = 0;
        __syncthreads();
        const uint32_t cnt = hist[tx];
        const uint32_t inc = topk_cands::prefix_sum(cnt);
        if (lane_id == device::kWarpThreads - 1) smem.warp_sums[warp_id] = inc;
        __syncthreads();
        uint32_t prefix = inc;
        for (uint32_t w = 0; w < warp_id; ++w) {
          prefix += smem.warp_sums[w];
        }
        const uint32_t above = total - prefix;
        if (above < remain && above + cnt >= remain) r.match[0] = tx, r.match[1] = above, r.match[2] = cnt;
        __syncthreads();
        const uint32_t bin = r.match[0];
        remain -= r.match[1];
        total = r.match[2];
        if (active) {
          const uint32_t b = (inv_id >> shift) & 0xFFu;
          if (b > bin) ids[atomicAdd(&r.counter, 1u)] = static_cast<int32_t>(~inv_id);
          active = b == bin;
        }
      }
    }
    if (active) {
      const uint32_t slot = atomicAdd(&r.eq_counter, 1u);
      if (slot < remain) ids[quota - remain + slot] = static_cast<int32_t>(~static_cast<uint32_t>(tie));
    }
  }

  SGL_DEVICE void select_row(int32_t* ids, const int32_t* indices_row) {
    auto& r = smem.radix;
    uint32_t prefix = 0, remain = kTopK, total = n;
    r.hist[0][tx] = 0;
    if (tx == 0) r.counter = 0, r.eq_counter = 0;
    __syncthreads();
#pragma unroll 1
    for (uint32_t round = 0; round < 4; ++round) {
      const uint32_t shift = 24 - 8 * round;
      const uint32_t matched = round == 0 ? 0u : ~0u << (shift + 8);
      const auto hist = r.hist[round % 2];
      for (uint32_t i = tx; i < n; i += kBlockSize) {
        const uint32_t key = order_key(row[i]);
        if (((key ^ prefix) & matched) == 0) atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
      }
      r.hist[(round + 1) % 2][tx] = 0;
      __syncthreads();
      const uint32_t cnt = hist[tx];
      const uint32_t inc = topk_cands::prefix_sum(cnt);
      if (lane_id == device::kWarpThreads - 1) smem.warp_sums[warp_id] = inc;
      __syncthreads();
      uint32_t below = inc;
      for (uint32_t w = 0; w < warp_id; ++w) {
        below += smem.warp_sums[w];
      }
      const uint32_t above = total - below;
      if (above < remain && above + cnt >= remain) r.match[0] = tx, r.match[1] = above, r.match[2] = cnt;
      __syncthreads();
      prefix |= r.match[0] << shift;
      remain -= r.match[1];
      total = r.match[2];
    }
    if constexpr (kDeterministic) {
      uint32_t id_prefix = 0, id_remain = remain, id_total = total;
      uint32_t id_rounds = 0;
#pragma unroll 1
      for (uint32_t round = 0; round < 4 && id_total > id_remain; ++round) {
        const uint32_t shift = 24 - 8 * round;
        const uint32_t matched = round == 0 ? 0u : ~0u << (shift + 8);
        const auto hist = r.hist[round % 2];
        for (uint32_t i = tx; i < n; i += kBlockSize) {
          if (order_key(row[i]) == prefix) {
            const uint32_t inv_id = ~static_cast<uint32_t>(indices_row[i]);
            if (((inv_id ^ id_prefix) & matched) == 0) atomicAdd(&hist[(inv_id >> shift) & 0xFFu], 1u);
          }
        }
        r.hist[(round + 1) % 2][tx] = 0;
        __syncthreads();
        const uint32_t cnt = hist[tx];
        const uint32_t inc = topk_cands::prefix_sum(cnt);
        if (lane_id == device::kWarpThreads - 1) smem.warp_sums[warp_id] = inc;
        __syncthreads();
        uint32_t below = inc;
        for (uint32_t w = 0; w < warp_id; ++w) {
          below += smem.warp_sums[w];
        }
        const uint32_t above = id_total - below;
        if (above < id_remain && above + cnt >= id_remain) r.match[0] = tx, r.match[1] = above, r.match[2] = cnt;
        __syncthreads();
        id_prefix |= r.match[0] << shift;
        id_remain -= r.match[1];
        id_total = r.match[2];
        id_rounds = round + 1;
      }
      const uint32_t id_mask = id_rounds == 0 ? 0u : (~0u << (32u - 8u * id_rounds));
      for (uint32_t i = tx; i < n; i += kBlockSize) {
        const uint32_t key = order_key(row[i]);
        if (key > prefix) {
          ids[atomicAdd(&r.counter, 1u)] = indices_row[i];
        } else if (key == prefix) {
          const int32_t key_idx = indices_row[i];
          const uint32_t inv_id = ~static_cast<uint32_t>(key_idx);
          const uint32_t hi = inv_id & id_mask;
          if (hi > id_prefix) {
            ids[atomicAdd(&r.counter, 1u)] = key_idx;
          } else if (hi == id_prefix) {
            const uint32_t slot = atomicAdd(&r.eq_counter, 1u);
            if (slot < id_remain) ids[kTopK - id_remain + slot] = key_idx;
          }
        }
      }
    } else {
      for (uint32_t i = tx; i < n; i += kBlockSize) {
        const uint32_t key = order_key(row[i]);
        if (key > prefix) {
          ids[atomicAdd(&r.counter, 1u)] = static_cast<int32_t>(i);
        } else if (key == prefix) {
          const uint32_t slot = atomicAdd(&r.eq_counter, 1u);
          if (slot < remain) ids[kTopK - remain + slot] = static_cast<int32_t>(i);
        }
      }
    }
  }

  // ---- the kernel body ---------------------------------------------------------------------

  SGL_DEVICE void run(const TopKCandidatesFP32Params& params) {
    using namespace device;
    const auto bx = blockIdx.x;
    const uint32_t spec_bytes = min(params.cap, kStageElems) * sizeof(float);

    // ---- prologue: warp 0 owns mbarriers and speculative 8 KB stage-0 copy; warps 4..7 zero hist ----
    if (warp_id == 0) {
      if (warp::elect_one_lane()) {
#pragma unroll
        for (uint32_t s = 0; s < kNumStages; ++s) {
          ptx::mbar_init(&smem.full_bar[s], 1);
        }
        ptx::fence_proxy_async_shared();
        ptx::mbar_arrive_expect_tx(&smem.full_bar[0], spec_bytes);
        PDLWaitPrimary<true>();
        ptx::cp_async_bulk_g2s(
            smem.data[0], assume_global(params.scores) + bx * params.scores_stride, spec_bytes, &smem.full_bar[0]);
      }
    } else if (warp_id == 1) {
      if (lane_id == 0) smem.emit_counter = 0;
    } else if (warp_id >= 4) {
      AlignedVector<uint32_t, 2> zeros;
      zeros.fill(0);
      static_loop<sizeof(smem.hist) / 8, kBlockSize - 128>(tx - 128, [&](uint32_t i) { zeros.store(smem.hist, i); });
    }
    PDLWaitPrimary<true>();
    row = assume_global(params.scores) + bx * params.scores_stride;
    const auto indices_row = assume_global(params.indices) + bx * params.indices_stride;
    const auto out = assume_global(params.out) + bx * params.out_stride;
    n = min(static_cast<uint32_t>(max(assume_global(params.count)[bx], 0)), params.cap);
    thr = assume_global(params.thr)[bx];
    const int32_t off = params.out_offsets != nullptr ? assume_global(params.out_offsets)[bx] : 0;
    __syncthreads();

    if (n <= kTopK) {
      if constexpr (kDeterministic) {
        constexpr uint32_t kQuads = kTopK / 4;
        constexpr uint32_t kPerThread = host::div_ceil(kQuads, kBlockSize);
#pragma unroll
        for (uint32_t r = 0; r < kPerThread; ++r) {
          const uint32_t q4 = r * kBlockSize + tx;
          if (q4 < kQuads) {
            AlignedVector<int32_t, 4> v;
            const uint32_t base = 4 * q4;
            if (base + 4 <= n) {
              v.load(indices_row, q4);
            } else {
#pragma unroll
              for (uint32_t i = 0; i < 4; ++i) {
                v[i] = base + i < n ? indices_row[base + i] : INT_MAX;
              }
            }
            v.store(smem.sel.ids, q4);
          }
        }
        __syncthreads();
        topk_cands::sort_and_store_selected_ids<kTopK, kBlockSize, true>(smem.sel.ids, out, off, tx, lane_id);
      } else {
        static_loop<kTopK, kBlockSize>(tx, [&](uint32_t t) { out[t] = t < n ? indices_row[t] + off : -1; });
      }
      if (warp_id == 0 && warp::elect_one_lane()) {
        ptx::mbar_wait_parity(&smem.full_bar[0], 0);
      }
      return PDLTriggerSecondary<true>();
    }

    const uint32_t num_stages = div_ceil(n, kStageElems);
    __builtin_assume(num_stages >= 1 && num_stages <= kMaxStages);
    if (warp_id == 0 && warp::elect_one_lane()) {
      if (num_stages > 1) load_stage(1, 1);
      if (num_stages > 2) load_stage(2, 2);
      ptx::cp_async_bulk_prefetch_l2(indices_row, (n * 4 + 15) / 16 * 16);
    }

    if (thr == -INFINITY) {
      float m = INFINITY;
      for (uint32_t i = 4 * tx; i < n; i += 4 * kBlockSize) {
        if (i + 4 <= n) {
          AlignedVector<float, 4> v;
          v.load(row + i);
          m = fminf(m, fminf(fminf(v[0], v[1]), fminf(v[2], v[3])));
        } else {
#pragma unroll
          for (uint32_t j = 0; j < 4; ++j) {
            if (i + j < n) m = fminf(m, row[i + j]);
          }
        }
      }
      m = warp::reduce_min(m);
      if (lane_id == 0) smem.warp_sums[warp_id] = __float_as_uint(m);
      __syncthreads();
      if (warp_id == 0) {
        m = warp::reduce_min(lane_id < kNumWarps ? __uint_as_float(smem.warp_sums[lane_id]) : INFINITY);
        if (lane_id == 0) smem.row_min = m;
      }
      __syncthreads();
      thr = smem.row_min;
    }

    // ---- pass 1: histogram over all stages (3-buffer ring; resident for n <= 6144) ----
    const bool resident = num_stages <= kNumStages;
    if (resident) {
#pragma unroll
      for (uint32_t s = 0; s < kNumStages; ++s) {
        if (s >= num_stages) break;
        ptx::mbar_wait_parity(&smem.full_bar[s], 0);
        hist_stage(s, s);
      }
    } else {
#pragma unroll 1
      for (uint32_t s = 0; s < num_stages; ++s) {
        const uint32_t buf = s % kNumStages;
        const uint32_t phase = (s / kNumStages) & 1u;
        ptx::mbar_wait_parity(&smem.full_bar[buf], phase);
        hist_stage(buf, s);
        if (s + kNumStages < num_stages) {
          ptx::fence_proxy_async_shared();
          __syncthreads();
          if (warp_id == 0 && warp::elect_one_lane()) load_stage(buf, s + kNumStages);
        }
      }
    }
    __syncthreads();

    find_pivot();
    const uint32_t pivot = smem.pivot_bin;
    const uint32_t count_above = smem.count_above;
    const uint32_t quota = kTopK - count_above;

    // ---- pass 2: emit bins above pivot, collect pivot bin into tie buffer ----
    const uint32_t code_hi = (pivot + 1) << kBinShift, code_lo = pivot << kBinShift;
    hi_x2 = (code_hi << 16) | code_hi, lo_x2 = (code_lo << 16) | code_lo;
    if (resident) {
      emit_resident(num_stages);
    } else {
      const uint32_t extra = num_stages - kNumStages;  // 1..3
#pragma unroll 1
      for (uint32_t i = 0; i < kNumStages; ++i) {
        const uint32_t res_s = extra + i;
        const uint32_t buf = res_s % kNumStages;
        emit_stage(buf, res_s);
        if (i < extra) {
          ptx::fence_proxy_async_shared();
          __syncthreads();
          if (warp_id == 0 && warp::elect_one_lane()) load_stage(buf, i);
        }
      }
#pragma unroll 1
      for (uint32_t i = 0; i < extra; ++i) {
        const uint32_t res_s = extra + i;
        const uint32_t buf = res_s % kNumStages;
        const uint32_t phase = ((res_s / kNumStages) + 1u) & 1u;
        ptx::mbar_wait_parity(&smem.full_bar[buf], phase);
        emit_stage(buf, i);
      }
    }
    PDLTriggerSecondary<true>();
    __syncthreads();

    // ---- rank the tie buffer by exact score ----
    const uint32_t num_ties = smem.emit_counter >> 16;
    const auto tie_ids = smem.sel.ids + count_above;
    if (num_ties > kTieCap) {
      select_row(smem.sel.ids, indices_row);
    } else {
      if constexpr (kDeterministic) {
        if (tx < num_ties) {
          const uint64_t tk = smem.sel.tie_key[tx];
          const uint32_t pos = ~static_cast<uint32_t>(tk);
          const uint32_t key_idx = static_cast<uint32_t>(indices_row[pos]);
          smem.sel.tie_key[tx] = (tk & 0xFFFFFFFF00000000ull) | ~key_idx;
        }
        __syncthreads();
      }
      if (num_ties <= quota) {
        if (tx < num_ties) tie_ids[tx] = static_cast<int32_t>(~static_cast<uint32_t>(smem.sel.tie_key[tx]));
      } else if (num_ties <= kWarpThreads) {
        rank_ties<1>(tie_ids, num_ties, quota);
      } else if (num_ties <= 2 * kWarpThreads) {
        rank_ties<2>(tie_ids, num_ties, quota);
      } else {
        radix_ties(tie_ids, num_ties, quota);
      }
    }
    __syncthreads();

    // ---- gather: quads of selected positions -> key indices (+ offset) -> out ----
    constexpr uint32_t kQuads = kTopK / 4;
    constexpr uint32_t kPerThread = host::div_ceil(kQuads, kBlockSize);
    if constexpr (kDeterministic) {
      if (num_ties <= kTieCap) {
        // Issue all above-pivot index gathers in flight before writing back to smem.sel.ids.
        AlignedVector<int32_t, 4> res[kPerThread];
#pragma unroll
        for (uint32_t r = 0; r < kPerThread; ++r) {
          const uint32_t q4 = r * kBlockSize + tx;
          const uint32_t base = 4 * q4;
          if (q4 < kQuads && base < count_above) {
            AlignedVector<int32_t, 4> ids;
            ids.load(smem.sel.ids, q4);
#pragma unroll
            for (uint32_t i = 0; i < 4; ++i) {
              res[r][i] = base + i < count_above ? indices_row[static_cast<uint32_t>(ids[i])] : ids[i];
            }
          }
        }
#pragma unroll
        for (uint32_t r = 0; r < kPerThread; ++r) {
          const uint32_t q4 = r * kBlockSize + tx;
          const uint32_t base = 4 * q4;
          if (q4 < kQuads && base < count_above) res[r].store(smem.sel.ids, q4);
        }
        __syncthreads();
      }
      topk_cands::sort_and_store_selected_ids<kTopK, kBlockSize>(smem.sel.ids, out, off, tx, lane_id);
    } else {
      AlignedVector<int32_t, 4> res[kPerThread];
#pragma unroll
      for (uint32_t r = 0; r < kPerThread; ++r) {
        const uint32_t q4 = r * kBlockSize + tx;
        if (q4 < kQuads) {
          AlignedVector<int32_t, 4> ids;
          ids.load(smem.sel.ids, q4);
#pragma unroll
          for (uint32_t i = 0; i < 4; ++i) {
            const auto id = static_cast<uint32_t>(ids[i]);
            res[r][i] = id < n ? indices_row[id] + off : -1;
          }
        }
      }
#pragma unroll
      for (uint32_t r = 0; r < kPerThread; ++r) {
        const uint32_t q4 = r * kBlockSize + tx;
        if (q4 < kQuads) res[r].store(out, q4);
      }
    }
  }
};

template <typename Impl>
__global__ __launch_bounds__(Impl::kBlockSize, Impl::kOccupancy)  //
    void topk_candidates_fp32_kernel(const __grid_constant__ TopKCandidatesFP32Params params) {
  alignas(128) extern __shared__ uint8_t smem_raw[];
  const uint32_t tx = threadIdx.x;
  Impl impl{
      .smem = *reinterpret_cast<typename Impl::Smem*>(smem_raw),
      .tx = tx,
      .warp_id = device::warp::reduce_max(tx / device::kWarpThreads),
      .lane_id = device::warp::get_lane_id(),
      .row = nullptr,
      .n = 0,
      .thr = 0.0f,
      .hi_x2 = 0,
      .lo_x2 = 0,
  };
  impl.run(params);
}

template <uint32_t kTopK, bool kDeterministic = false>
struct TopKCandidatesFP32Kernel {
  using C = TopKCandidatesFP32Impl<kTopK, kDeterministic>;
  static constexpr auto kernel = topk_candidates_fp32_kernel<C>;

  static void
  run(const tvm::ffi::TensorView scores,
      const tvm::ffi::TensorView indices,
      const tvm::ffi::TensorView count,
      const tvm::ffi::TensorView thr,
      const tvm::ffi::Optional<tvm::ffi::TensorView> out_offsets,
      const tvm::ffi::TensorView out) {
    using namespace host;
    auto R = SymbolicSize{"rows"};
    auto L = SymbolicSize{"cap"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({R, L})  // scores
        .with_strides({-1, 1})
        .with_dtype<fp32_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(scores);
    TensorMatcher({R, L})  // indices
        .with_strides({-1, 1})
        .with_dtype<int32_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(indices);
    TensorMatcher({R})  // count
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(count);
    TensorMatcher({R})  // thr
        .with_dtype<fp32_t>()
        .with_device(device_)
        .verify(thr);
    TensorMatcher({R, kTopK})  // out
        .with_strides({-1, 1})
        .with_dtype<int32_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(out);
    if (out_offsets.has_value()) {
      TensorMatcher({R})  // out_offsets
          .with_dtype<int32_t>()
          .with_device(device_)
          .verify(out_offsets.value());
    }
    const auto cap = L.unwrap();
    // cp.async.bulk stage copies require 16-byte multiple sizes and stay within [0, cap).
    CHECK_HOST(cap >= 4 && cap <= C::kMaxCands && cap % 4 == 0)
        << "cap must be a multiple of 4 in [4, " << C::kMaxCands << "], got " << cap;
    const auto num_rows = R.unwrap();
    if (num_rows == 0) return;
    const auto params = TopKCandidatesFP32Params{
        .scores = static_cast<const float*>(scores.data_ptr()),
        .indices = static_cast<const int32_t*>(indices.data_ptr()),
        .count = static_cast<const int32_t*>(count.data_ptr()),
        .thr = static_cast<const float*>(thr.data_ptr()),
        .out_offsets = out_offsets.has_value() ? static_cast<const int32_t*>(out_offsets.value().data_ptr()) : nullptr,
        .out = static_cast<int32_t*>(out.data_ptr()),
        .scores_stride = scores.stride(0),
        .indices_stride = indices.stride(0),
        .out_stride = out.stride(0),
        .cap = static_cast<uint32_t>(cap),
    };
    const auto device = device_.unwrap();
    runtime::set_max_dynamic_smem_per_device<kernel>(device, C::kSmemBytes);
    LaunchKernel(static_cast<uint32_t>(num_rows), C::kBlockSize, device, C::kSmemBytes)
        .config({.use_pdl = true})(kernel, params);
  }
};

}  // namespace sglang
