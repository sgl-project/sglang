// bf16 specialization of the candidate top-k: one CTA per row, at most 12288 bf16
// candidates (all >= the row's threshold T) -> k key indices, exact over the bf16 values;
// which copies of the k-th value are taken is unspecified.
//
// The scheme of the fp32 kernel in the bf16 domain: y = score - T computed as bf16x2 (two elements
// per instruction, rounded to nearest, so monotone in the score); the high bits of y (exponent and
// 5 or 6 mantissa bits) over the window [2^-16, 2^16), clamped, index a 1024- or 2048-bin
// histogram; a block prefix from the top finds the bin holding rank k; a second pass compares y
// against the bin's two bf16 edges, emits the higher bins and collects the rank-k bin. The counters
// are 32-bit and count by one: bf16 rows put many lanes of a warp into one bin, and only
// `red.add 1` merges same-address lanes.
//
// The rank-k bin is buffered as (order key of the score) << 16 | (0xFFFF - position) and ranked by
// one warp ballot per tie up to 64 ties; up to 256 ties, a bin of one value takes any `quota` of
// them and otherwise a CTA radix select over the 16-bit order keys (two rounds) finds the k-th
// value. A wider bin (wide exact ties, e.g. a row of all-zero scores) falls back to a CTA radix select
// over the whole row, read from global memory.
//
// The whole row (24 KB) stays resident in three shared-memory stages. T = -inf rows (short rows that
// keep every key) use the row minimum as T.
//
// Slab layouts (`layout`, per row; a null `layout` means 0 for every row): 0, the candidates at the
// row's first `count` positions, filled by bulk TMA (a T = -inf row holds every key in key order, so
// position t is key t and the index slab is not read); 1 and 2, the banked slabs of the fp4 indexer
// (fp4_indexer.cuh): `meta` holds the banks' counts, read segment by segment into the stages,
// and a selected position maps back through the segment table. Layout 1 entries are {bf16 score << 16
// | index} in the index slab; layout 2 keeps the score and the index at the same position of the two
// slabs. A layout-1 row whose banks fit the shared-memory slots is selected in place on a speculative
// copy of the banks' heads.
//
// NaN scores are excluded by construction (the indexer emits finite logits >= T).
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
#include <cstdint>

namespace sglang {

struct TopKCandidatesBF16Params {
  const uint32_t* __restrict__ scores;  // [rows, cap] bf16, viewed as packed pairs
  const int32_t* __restrict__ indices;  // [rows, cap]
  const int32_t* __restrict__ count;
  const int32_t* __restrict__ layout;  // nullable ([rows], 0 for every row when null): see the file comment
  const int32_t* __restrict__ meta;    // [rows, 16]: bank counts 0..7, spill 8, bank cap 9, banks 10
  const float* __restrict__ thr;
  const int32_t* __restrict__ out_offsets;  // nullable: added to every emitted index
  int32_t* __restrict__ out;
  int64_t scores_stride;  // in packed pairs
  int64_t indices_stride;
  int64_t out_stride;
  uint32_t cap;  // slab width: a row's count past it is clipped (the indexer keeps counting on overflow)
};

// The bf16 candidate top-k of one row: one CTA per row, `run` is the kernel body.
// kTopK_ Selected elements per row (512 / 1024 / 2048).
template <uint32_t kTopK_>
struct TopKCandidatesBF16Impl {
  static constexpr uint32_t kTopK = kTopK_;
  static constexpr uint32_t kBlockSize = 256;
  static constexpr uint32_t kNumWarps = kBlockSize / device::kWarpThreads;
  static constexpr uint32_t kMaxCands = 12288;
  static constexpr uint32_t kStageElems = 4096;
  static constexpr uint32_t kNumStages = kMaxCands / kStageElems;  // the whole row stays resident
  static constexpr uint32_t kStageBytes = kStageElems * 2;
  static constexpr uint32_t kVecElems = 8;                                   // bf16 per 16 B vector
  static constexpr uint32_t kGroups = kStageElems / kVecElems / kBlockSize;  // vectors per thread per stage
  static constexpr uint32_t kElemsPerThread = kGroups * kVecElems;           // per stage
  // bins: (bf16 bits of y) >> kBinShift, i.e. exponent and 7 - kBinShift mantissa bits, minus the
  // window base 2^-16; 32 octaves. 1024 bins for k <= 1024 (the smaller histogram is what fits 7
  // CTAs per SM there; measured 7-11% faster than 2048 bins at 6); 2048 for k = 2048, whose
  // 8 KB of selected ids hold it at 6 CTAs anyway and whose bf16 rows have wide ties
  static constexpr uint32_t kBinShift = kTopK == 2048 ? 1 : 2;
  static constexpr uint32_t kNumBins = 32u << (7 - kBinShift);
  static constexpr uint32_t kBinBase = (127 - 16) << (7 - kBinShift);
  static constexpr uint32_t kTieCap = 256;  // one tie key per thread in radix_ties
  // One 16 B vector per thread limits register pressure in select_row.
  static constexpr uint32_t kRowStep = kVecElems * kBlockSize;
  static_assert(kTopK == 512 || kTopK == 1024 || kTopK == 2048);
  static_assert(kElemsPerThread <= 16);  // one 16-bit mask per class per stage
  static_assert(kMaxCands < 0x10000);    // every counter packs in 16 bits, positions in 16 bits

  struct Smem {
    union {
      alignas(16) uint32_t hist[kNumBins + 4];  // + a junk bin (kNumBins) for the invalid tail lanes
      struct {
        int32_t ids[kTopK];         // selected positions in the row
        uint32_t tie_key[kTieCap];  // composite keys of the rank-k bin: higher = taken first
      } sel;
      struct {  // refine_pivot: a 256-bin histogram and its results, past the selection
        uint32_t skip[kTopK + kTieCap];
        uint32_t hist[256];
        uint32_t byte, above, extra, eq;
      } refine;
    };
    union {
      uint32_t warp_sums[kNumWarps];
      float warp_min[kNumWarps];  // T = -inf rows: the warps' minima
    };
    float warp_max[kNumWarps];  // T = -inf rows: the warps' maxima
    uint32_t pivot_bin;
    uint32_t count_above;
    uint32_t emit_counter;  // packed (ties << 16 | above-pivot)
    float row_min, row_max;
    // banked rows: segment s (banks 0..7, then the spill zone) = {first logical entry, first slab position - first
    // logical entry, first slab position, -}; entry 9 = {n, ...}
    alignas(16) uint32_t seg[10][4];
    uint32_t num_segs;     // segments up to the last non-empty one
    uint32_t staged;       // the row is selected in place on the speculative copy
    int32_t layout;        // the row's layout (warp 1)
    uint32_t slot_cnt[4];  // staged rows: the banks' counts
    alignas(8) uint64_t full_bar[kNumStages];
    alignas(8) uint64_t spec_bar;  // the speculative bank copy
    union alignas(128) {
      uint32_t data[kNumStages][kStageElems / 2];  // packed bf16 pairs
      struct {  // radix_ties / select_row scratch: the stage buffers are dead after pass 2
        uint32_t hist[2][256];
        uint32_t match[3];  // bin, count above it, count in it
        uint32_t counter, eq_counter;
        uint32_t value_min[kNumWarps], value_max[kNumWarps];
      } radix;
    };
  };
  static constexpr uint32_t kSmemBytes = sizeof(Smem);
  // the launch-bounds occupancy target: whatever the shared memory allows on a 228 KB SM
  static constexpr uint32_t kOccupancy = std::min(228u * 1024u / (kSmemBytes + 1024u), 2048u / kBlockSize);

  Smem& smem;
  const uint32_t tx, warp_id, lane_id;
  const uint32_t* row;        // packed scores of this row
  uint32_t n;                 // candidates, at most kMaxCands
  float thr;                  // T; the row minimum on T = -inf rows
  uint32_t thr_x2;            // T rounded toward -inf to bf16, twice
  uint32_t num_stages;        // 1 .. 3
  uint32_t pivot;             // the rank-k bin
  uint32_t hi_x2, lo_x2;      // pass 2: bf16 values of the pivot bin's upper and lower edges, twice
  float lin_scale, lin_bias;  // T = -inf rows: bin = (score - min) * kNumBins / (max - min)
  bool packed;                // the row's candidates are banked (no bulk copy)
  bool wide;                  // banked with separate score / index slabs (layout 2)
  bool staged;                // packed row selected in place on the speculative copy
  bool two_groups;            // staged rows: some bank holds more than 64 vectors (group 1 is used)
  uint32_t spec_p;            // staged rows: this thread's group-0 vector (first slot entry); group g at + 512 g
  int32_t spec_left;          // staged rows: entries of its slot from that vector on

  // Speculative staging: before any per-row load, the first kSpecLen entries of each of kSpecBanks banks (bank b at
  // b * cap / kSpecBanks of the index slab) are bulk-copied to slot b (capacity kSlotCap) at kSpecOff (past stage 0,
  // so a layout-0 row's stage 0 and the radix_ties scratch never overlap it). A layout-1 row with k < n, a finite
  // T, kSpecBanks banks of at most kSlotCap entries and no spill is selected in place on the slots' 4 B entries
  // {bf16 score << 16 | key - start}: positions are slot entries. A bank past kSpecLen gets its rest by a second copy
  // once the counts are known (full_bar[1]). Every other row waits for the copy before it writes the stage buffers
  // or exits.
  static constexpr uint32_t kSpecBanks = 4;
  static constexpr uint32_t kSpecLen = 512;
  static constexpr uint32_t kSlotCap = 1016;
  static constexpr uint32_t kSpecOff = kStageBytes;
  // slot b starts at b * (kSlotCap + 4) entries (+ 28 banks mod 32): the two slots read by one 8-lane LDS.128 phase
  // never share a bank, so the phase is conflict-free
  static constexpr uint32_t kSpecEntries = kSpecBanks * (kSlotCap + 4);
  static_assert(kSlotCap % 8 == 0 && (kSlotCap + 4) % 32 == 28 && kSpecLen % 4 == 0 && kSpecLen <= kSlotCap);
  static_assert(kSpecOff + 4 * kSpecEntries <= kNumStages * kStageBytes);
  SGL_DEVICE static uint32_t slot_base(uint32_t b) {
    return b * (kSlotCap + 4);
  }
  SGL_DEVICE static bool spec_ok(const TopKCandidatesBF16Params& params) {
    return params.cap % (4 * kSpecBanks) == 0 && params.cap / kSpecBanks >= kSlotCap && params.indices_stride % 4 == 0;
  }
  SGL_DEVICE const uint32_t* stg() const {
    return reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(&smem.data[0][0]) + kSpecOff);
  }

  // 4 consecutive 16-bit values (2 per word) to base[d..d + 4), the first cnt - e of them
  SGL_DEVICE static void
  store_quad(uint16_t* base, uint32_t d, bool even, uint32_t e, uint32_t cnt, uint32_t lo, uint32_t hi) {
    if (e + 4 <= cnt) {
      if (even) {
        reinterpret_cast<uint32_t*>(base)[d / 2] = lo;
        reinterpret_cast<uint32_t*>(base)[d / 2 + 1] = hi;
      } else {
        base[d] = static_cast<uint16_t>(lo);
        reinterpret_cast<uint32_t*>(base)[(d + 1) / 2] = __byte_perm(lo, hi, 0x5432);
        base[d + 3] = static_cast<uint16_t>(hi >> 16);
      }
    } else if (e < cnt) {
#pragma unroll
      for (uint32_t i = 0; i < 4; ++i) {
        if (e + i < cnt) base[d + i] = static_cast<uint16_t>((i < 2 ? lo : hi) >> (16 * (i % 2)));
      }
    }
  }

  // Banked candidates (not staged) -> bf16 scores at dst[0, n) in logical order, from the slabs in global memory.
  SGL_DEVICE void convert_banked(uint16_t* dst, uint32_t n, const int32_t* indices_row) {
    using namespace device;
    // banked entries -> the stage buffers' bf16 scores in logical order. Each segment goes to a group of G warps
    // (G = 8 / segments, rounded down to a power of two), so all segments load at once; up to kBatch quads per
    // lane in flight. Work unit: a quad of 4 consecutive entries (bank caps are multiples of 4, so a quad never
    // leaves its bank): one vector load, two 4 B stores when the segment's first logical position is even, else
    // four 2 B stores
    const uint16_t* const scores16 = reinterpret_cast<const uint16_t*>(row);
    const uint32_t num_segs = smem.num_segs;
    const uint32_t lg = num_segs <= 1 ? 3u : num_segs == 2 ? 2u : num_segs <= 4 ? 1u : 0u;  // log2 G
    const uint32_t li = ((warp_id & ((1u << lg) - 1)) << 5) + lane_id, step = (4 * kWarpThreads) << lg;
    constexpr uint32_t kBatch = 3;
    for (uint32_t sg = warp_id >> lg; sg < num_segs; sg += kNumWarps >> lg) {
      const uint32_t first = smem.seg[sg][0], start = smem.seg[sg][2], cnt = smem.seg[sg + 1][0] - first;
      const bool even = (first & 1u) == 0;
      for (uint32_t e0 = 4 * li; e0 < cnt; e0 += kBatch * step) {
        uint32_t v[kBatch][2];  // the quads' bf16 scores, 2 per word
#pragma unroll
        for (uint32_t j = 0; j < kBatch; ++j) {
          const uint32_t e = e0 + j * step;
          v[j][0] = v[j][1] = 0;
          if (e < cnt) {
            if (wide) {
              AlignedVector<uint32_t, 2> h;
              h.load(scores16 + start + e);
              v[j][0] = h[0];
              v[j][1] = h[1];
            } else {
              AlignedVector<uint32_t, 4> w;
              w.load(indices_row + start + e);
              v[j][0] = __byte_perm(w[0], w[1], 0x7632);
              v[j][1] = __byte_perm(w[2], w[3], 0x7632);
            }
          }
        }
#pragma unroll
        for (uint32_t j = 0; j < kBatch; ++j) {
          const uint32_t e = e0 + j * step, d = first + e;
          store_quad(dst, d, even, e, cnt, v[j][0], v[j][1]);
        }
      }
    }
  }

  // logical candidate e < n (banks in order, then the spill zone) -> slab position (smem.seg)
  SGL_DEVICE uint32_t phys(uint32_t e) const {
    uint32_t o = 0;
    for (uint32_t s = 1; s < smem.num_segs; ++s) {
      const auto fo = *reinterpret_cast<const uint2*>(&smem.seg[s][0]);  // {first, offset}
      o = e >= fo.x ? fo.y : o;
    }
    return e + o;
  }

  // ---- per-element helpers -----------------------------------------------------------------

  // y = score - T for the two bf16 of `w`, as bf16x2 bits (>= 0 by the slab contract; -0 when
  // score = -0 and T = +0).
  SGL_DEVICE uint32_t y_of(uint32_t w) const {
    uint32_t y;
    asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(y) : "r"(w), "r"(thr_x2));
    return y;
  }

  // The two bins of a bf16x2 y, packed u16x2: (bits >> kBinShift) clamped to the window (masking
  // the sign of a -0 y). The clamp keeps the order: y below 2^-16 (incl. 0) in bin 0, above 2^16 in
  // the top bin.
  SGL_DEVICE static uint32_t bins_of(uint32_t y) {
    constexpr uint32_t kLo = kBinBase << 16 | kBinBase, kHi = (kBinBase + kNumBins - 1) * 0x10001u;
    uint32_t b = (y >> kBinShift) & ((0x7FFFu >> kBinShift) * 0x10001u);
    asm("max.u16x2 %0, %0, %1;\n\tmin.u16x2 %0, %0, %2;" : "+r"(b) : "r"(kLo), "r"(kHi));
    return b - kLo;  // no borrow between the halves: both are >= the base
  }

  // T = -inf rows: the two linear bins of a bf16x2 score over the row's [min, max], packed u16x2.
  SGL_DEVICE uint32_t lin_bins(uint32_t w) const {
    uint32_t lo, hi;
    asm("cvt.rzi.sat.u32.f32 %0, %1;" : "=r"(lo) : "f"(fmaf(__uint_as_float(w << 16), lin_scale, lin_bias)));
    asm("cvt.rzi.sat.u32.f32 %0, %1;" : "=r"(hi) : "f"(fmaf(__uint_as_float(w & 0xFFFF0000u), lin_scale, lin_bias)));
    return min(lo, kNumBins - 1) | min(hi, kNumBins - 1) << 16;
  }

  // Per-half 0xFFFF / 0x0000 mask of `a >= b` on packed bf16x2.
  SGL_DEVICE static uint32_t set_ge_bf16x2(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("set.ge.u32.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
  }

  // One hit bit per element of an 8-wide vector from its four per-half masks.
  SGL_DEVICE static uint32_t pack_hits8(uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3) {
    // one flag byte per element (0xFF / 0x00), then signed dot products turn them into bits
    const auto lo = __byte_perm(m0, m1, 0x7531);
    const auto hi = __byte_perm(m2, m3, 0x7531);
    const auto nib = __dp4a(static_cast<int>(lo), static_cast<int>(0xF8FCFEFFu), 0);                 // -1,-2,-4,-8
    return static_cast<uint32_t>(__dp4a(static_cast<int>(hi), static_cast<int>(0x80C0E0F0u), nib));  // -16..-128
  }

  // Order-preserving 16-bit key of the bf16 `raw`: negatives below positives, -0 keyed as +0.
  SGL_DEVICE static uint32_t order_key(uint32_t raw) {
    raw = raw == 0x8000u ? 0u : raw;
    return raw & 0x8000u ? ~raw & 0xFFFFu : raw | 0x8000u;
  }

  // Composite rank key of the bf16 `raw` at row position `pos`: the order key above the inverted position.
  SGL_DEVICE static uint32_t composite_key(uint32_t raw, uint32_t pos) {
    return order_key(raw) << 16 | (0xFFFFu - pos);
  }

  // ---- stages ------------------------------------------------------------------------------
  // Stage s holds row positions s * kStageElems + [0, stage_len(s)). In a buffer, thread `tx`
  // owns `kGroups` vectors of 8: vector g is the 16 B vector g * kBlockSize + tx.

  SGL_DEVICE uint32_t stage_len(uint32_t s) const {
    return min(n - s * kStageElems, kStageElems);
  }

  // Bulk-copy stage `s` into its buffer. Issuer lane only.
  SGL_DEVICE void load_stage(uint32_t s) {
    const uint32_t bytes = (stage_len(s) * 2 + 15) / 16 * 16;  // the row has room past `count`
    device::ptx::mbar_arrive_expect_tx(&smem.full_bar[s], bytes);
    device::ptx::cp_async_bulk_g2s(smem.data[s], row + s * kStageElems / 2, bytes, &smem.full_bar[s]);
  }

  // Pass 1 over stage `s`: count it into the histogram (kLinear: the T = -inf rows' linear bins).
  template <bool kLinear>
  SGL_DEVICE void hist_stage(uint32_t s) {
    const uint32_t n_s = stage_len(s);
#pragma unroll
    for (uint32_t g = 0; g < kGroups; ++g) {
      const uint32_t pos = kVecElems * (g * kBlockSize + tx);
      if (pos >= n_s) break;
      device::AlignedVector<uint32_t, 4> v;
      v.load(smem.data[s], g * kBlockSize + tx);
      const uint32_t nv = min(n_s - pos, kVecElems);
#pragma unroll
      for (uint32_t w = 0; w < 4; ++w) {
        // elements past the row count into the junk bin: an unconditional +1 stays a merging
        // atomic, a guarded one becomes a branch per element
        const uint32_t b = kLinear ? lin_bins(v[w]) : bins_of(y_of(v[w]));
        atomicAdd(&smem.hist[2 * w < nv ? b & 0xFFFFu : kNumBins], 1u);
        atomicAdd(&smem.hist[2 * w + 1 < nv ? b >> 16 : kNumBins], 1u);
      }
    }
  }

  // Pass 2 over stage `s`: one 16-bit hit mask per thread per class (bit 8g + j: element j of
  // vector g) -> packed warp scan -> one shared atomic per warp (above-pivot | ties << 16); slots
  // land in arrival order. kLinear: the classes come from the linear bins against the pivot.
  template <bool kLinear>
  SGL_DEVICE void emit_stage(uint32_t s) {
    const uint32_t n_s = stage_len(s);
    uint32_t gt_mask = 0, ge_mask = 0;
#pragma unroll
    for (uint32_t g = 0; g < kGroups; ++g) {
      const uint32_t pos = kVecElems * (g * kBlockSize + tx);
      if (pos >= n_s) break;
      device::AlignedVector<uint32_t, 4> v;
      v.load(smem.data[s], g * kBlockSize + tx);
      uint32_t gt, ge;
      if constexpr (kLinear) {
        const uint32_t pivot_x2 = pivot * 0x10001u;
        uint32_t b[4];
#pragma unroll
        for (uint32_t w = 0; w < 4; ++w) {
          b[w] = lin_bins(v[w]);
        }
        gt = pack_hits8(
            __vcmpgtu2(b[0], pivot_x2),
            __vcmpgtu2(b[1], pivot_x2),
            __vcmpgtu2(b[2], pivot_x2),
            __vcmpgtu2(b[3], pivot_x2));
        ge = pack_hits8(
            __vcmpgeu2(b[0], pivot_x2),
            __vcmpgeu2(b[1], pivot_x2),
            __vcmpgeu2(b[2], pivot_x2),
            __vcmpgeu2(b[3], pivot_x2));
      } else {
        uint32_t y[4];
#pragma unroll
        for (uint32_t w = 0; w < 4; ++w) {
          y[w] = y_of(v[w]);
        }
        gt = pack_hits8(
            set_ge_bf16x2(y[0], hi_x2),
            set_ge_bf16x2(y[1], hi_x2),
            set_ge_bf16x2(y[2], hi_x2),
            set_ge_bf16x2(y[3], hi_x2));
        ge = pack_hits8(
            set_ge_bf16x2(y[0], lo_x2),
            set_ge_bf16x2(y[1], lo_x2),
            set_ge_bf16x2(y[2], lo_x2),
            set_ge_bf16x2(y[3], lo_x2));
      }
      const uint32_t valid = (1u << min(n_s - pos, kVecElems)) - 1;
      gt_mask |= (gt & valid) << (kVecElems * g);
      ge_mask |= (ge & valid) << (kVecElems * g);
    }
    uint32_t eq_mask = ge_mask & ~gt_mask;
    const uint32_t before =
        topk_cands::warp_reserve(__popc(gt_mask) | __popc(eq_mask) << 16, &smem.emit_counter, lane_id);
    uint32_t gt_slot = before & 0xFFFFu;
    uint32_t eq_slot = before >> 16;
    const uint32_t base = s * kStageElems;
    // above the pivot (dense per vector): predicated stores at compile-time positions, a one-add
    // running slot; a vector without hits (often a whole warp's, past the row) is skipped
#pragma unroll
    for (uint32_t g = 0; g < kGroups; ++g) {
      if (((gt_mask >> (kVecElems * g)) & 0xFFu) == 0) continue;
#pragma unroll
      for (uint32_t j = 0; j < kVecElems; ++j) {
        const bool hit = (gt_mask >> (kVecElems * g + j)) & 1u;
        if (hit) smem.sel.ids[gt_slot] = base + kVecElems * (g * kBlockSize + tx) + j;
        gt_slot += hit ? 1u : 0u;
      }
    }
    // the pivot bin (sparse)
    for (; eq_mask != 0; eq_mask &= eq_mask - 1, ++eq_slot) {
      const uint32_t e = __ffs(eq_mask) - 1;
      const uint32_t i = kVecElems * ((e / kVecElems) * kBlockSize + tx) + e % kVecElems;
      const uint32_t raw = (smem.data[s][i / 2] >> (16 * (i % 2))) & 0xFFFFu;
      const uint32_t key = composite_key(raw, base + i);
      if (eq_slot < kTieCap) smem.sel.tie_key[eq_slot] = key;
    }
  }

  // ---- staged rows: pass 1 / pass 2 on the slots in place ------------------------------------
  // The slots form one stage of 4 B entries read as 8-entry vectors (2 LDS.128 each); a vector never straddles two
  // slots (kSlotCap % 8 == 0), and its valid entries are those below its slot's count.
  // Thread tx owns, in group g, vector (tx >> 4) * 4 + (tx & 3) + 64 g of slot (tx >> 2) & 3: a slot's leading
  // vectors (the valid ones) spread over the leading warps, as a layout-0 row's leading positions do.
  static constexpr uint32_t kSlotVecs = kSlotCap / kVecElems;
  static_assert(kSpecBanks == 4 && kBlockSize == 256 && kGroups == 2 && kSlotVecs <= 128);

  // valid entries (0..8) of this thread's group-g vector
  SGL_DEVICE uint32_t spec_nv(uint32_t g) const {
    return static_cast<uint32_t>(min(max(spec_left - static_cast<int32_t>(64 * kVecElems * g), 0), 8));
  }

  // 8 staged entries from `p` (4-aligned) -> their bf16 scores as 4 bf16x2 words (a stage vector)
  SGL_DEVICE void load8(uint32_t p, uint32_t (&v)[4]) const {
    device::AlignedVector<uint32_t, 4> a, b;
    a.load(stg() + p);
    b.load(stg() + p + 4);
    v[0] = __byte_perm(a[0], a[1], 0x7632);
    v[1] = __byte_perm(a[2], a[3], 0x7632);
    v[2] = __byte_perm(b[0], b[1], 0x7632);
    v[3] = __byte_perm(b[2], b[3], 0x7632);
  }

  SGL_DEVICE void hist_staged() {
#pragma unroll
    for (uint32_t g = 0; g < kGroups; ++g) {
      if (g > 0 && !two_groups) break;
      const uint32_t nv = spec_nv(g);
      if (nv == 0) continue;
      uint32_t v[4];
      load8(spec_p + 64 * kVecElems * g, v);
#pragma unroll
      for (uint32_t w = 0; w < 4; ++w) {
        const uint32_t b = bins_of(y_of(v[w]));
        atomicAdd(&smem.hist[2 * w < nv ? b & 0xFFFFu : kNumBins], 1u);
        atomicAdd(&smem.hist[2 * w + 1 < nv ? b >> 16 : kNumBins], 1u);
      }
    }
  }

  SGL_DEVICE void emit_staged() {
    uint32_t gt_mask = 0, ge_mask = 0;
#pragma unroll
    for (uint32_t g = 0; g < kGroups; ++g) {
      if (g > 0 && !two_groups) break;
      const uint32_t nv = spec_nv(g);
      if (nv == 0) continue;
      uint32_t v[4], y[4];
      load8(spec_p + 64 * kVecElems * g, v);
#pragma unroll
      for (uint32_t w = 0; w < 4; ++w) {
        y[w] = y_of(v[w]);
      }
      const uint32_t gt = pack_hits8(
          set_ge_bf16x2(y[0], hi_x2),
          set_ge_bf16x2(y[1], hi_x2),
          set_ge_bf16x2(y[2], hi_x2),
          set_ge_bf16x2(y[3], hi_x2));
      const uint32_t ge = pack_hits8(
          set_ge_bf16x2(y[0], lo_x2),
          set_ge_bf16x2(y[1], lo_x2),
          set_ge_bf16x2(y[2], lo_x2),
          set_ge_bf16x2(y[3], lo_x2));
      const uint32_t valid = (1u << nv) - 1;
      gt_mask |= (gt & valid) << (kVecElems * g);
      ge_mask |= (ge & valid) << (kVecElems * g);
    }
    uint32_t eq_mask = ge_mask & ~gt_mask;
    const uint32_t before =
        topk_cands::warp_reserve(__popc(gt_mask) | __popc(eq_mask) << 16, &smem.emit_counter, lane_id);
    uint32_t gt_slot = before & 0xFFFFu;
    uint32_t eq_slot = before >> 16;
#pragma unroll
    for (uint32_t g = 0; g < kGroups; ++g) {
      if (((gt_mask >> (kVecElems * g)) & 0xFFu) == 0) continue;
#pragma unroll
      for (uint32_t j = 0; j < kVecElems; ++j) {
        const bool hit = (gt_mask >> (kVecElems * g + j)) & 1u;
        if (hit) smem.sel.ids[gt_slot] = spec_p + 64 * kVecElems * g + j;
        gt_slot += hit ? 1u : 0u;
      }
    }
    for (; eq_mask != 0; eq_mask &= eq_mask - 1, ++eq_slot) {
      const uint32_t e = __ffs(eq_mask) - 1;
      const uint32_t p = spec_p + 64 * (e / kVecElems) * kVecElems + e % kVecElems;
      const uint32_t key = composite_key(stg()[p] >> 16, p);
      if (eq_slot < kTieCap) smem.sel.tie_key[eq_slot] = key;
    }
  }

  // ---- pivot-bin overflow ------------------------------------------------------------------
  // A pivot bin spans several bf16 values. When it holds more than kTieCap candidates, the tie buffer keeps only the
  // first kTieCap in arrival order, which can drop a value above the k-th one. refine_pivot (whole CTA, rare: only
  // when the bin overflows) narrows the pivot to the exact k-th value: two 256-bin rounds over the bin members'
  // order-preserving 16-bit keys find it, members above it join the above-pivot ids, and the tie buffer is refilled
  // with the members equal to it, so only copies of the k-th value can be truncated.

  // order-preserving 16-bit key of a bf16 (as composite_key's high half)
  SGL_DEVICE static uint32_t order16(uint32_t raw) {
    raw = raw == 0x8000u ? 0u : raw;
    return raw & 0x8000u ? ~raw & 0xFFFFu : raw | 0x8000u;
  }

  // f(raw, pos) for every candidate in the pivot bin (the same members and positions as emit_stage / emit_staged)
  template <bool kLinear, typename F>
  SGL_DEVICE void for_pivot_members(F&& f) const {
    const auto in_bin = [&](uint32_t raw) {
      const uint32_t w = raw * 0x10001u;
      return ((kLinear ? lin_bins(w) : bins_of(y_of(w))) & 0xFFFFu) == pivot;
    };
    if (staged) {
#pragma unroll
      for (uint32_t g = 0; g < kGroups; ++g) {
        if (g > 0 && !two_groups) break;
        const uint32_t nv = spec_nv(g);
        for (uint32_t j = 0; j < nv; ++j) {
          const uint32_t p = spec_p + 64 * kVecElems * g + j;
          const uint32_t raw = stg()[p] >> 16;
          if (in_bin(raw)) f(raw, p);
        }
      }
      return;
    }
    for (uint32_t s = 0; s < num_stages; ++s) {
      const uint32_t n_s = stage_len(s);
      for (uint32_t i = tx; i < n_s; i += kBlockSize) {
        const uint32_t raw = (smem.data[s][i / 2] >> (16 * (i % 2))) & 0xFFFFu;
        if (in_bin(raw)) f(raw, s * kStageElems + i);
      }
    }
  }

  // thread 0: the bin b of h (256 bins, counted from the top) holding rank `need` (1-based); smem.refine.byte = b,
  // smem.refine.above = the count in the bins above b
  SGL_DEVICE void refine_scan(uint32_t need) {
    if (tx == 0) {
      uint32_t above = 0, b = 255;
      for (;; --b) {
        const uint32_t c = smem.refine.hist[b];
        if (above + c >= need || b == 0) break;
        above += c;
      }
      smem.refine.byte = b;
      smem.refine.above = above;
    }
  }

  template <bool kLinear>
  SGL_DEVICE void refine_pivot() {
    auto& r = smem.refine;
    const uint32_t count_above = smem.count_above;
    const uint32_t quota = kTopK - count_above;  // >= 1
    // round 0: high byte of the key
    r.hist[tx] = 0;  // kBlockSize == 256
    __syncthreads();
    for_pivot_members<kLinear>([&](uint32_t raw, uint32_t) { atomicAdd(&r.hist[order16(raw) >> 8], 1u); });
    __syncthreads();
    refine_scan(quota);
    __syncthreads();
    const uint32_t hi_byte = r.byte, above0 = r.above;
    __syncthreads();
    // round 1: low byte within that high byte
    r.hist[tx] = 0;
    __syncthreads();
    for_pivot_members<kLinear>([&](uint32_t raw, uint32_t) {
      const uint32_t k = order16(raw);
      if ((k >> 8) == hi_byte) atomicAdd(&r.hist[k & 0xFFu], 1u);
    });
    __syncthreads();
    refine_scan(quota - above0);
    if (tx == 0) r.extra = 0, r.eq = 0;
    __syncthreads();
    const uint32_t kth = hi_byte << 8 | r.byte;  // the k-th value's key
    // members above it are selected outright; members equal to it refill the tie buffer
    for_pivot_members<kLinear>([&](uint32_t raw, uint32_t pos) {
      const uint32_t k = order16(raw);
      if (k > kth) {
        smem.sel.ids[count_above + atomicAdd(&r.extra, 1u)] = static_cast<int32_t>(pos);
      } else if (k == kth) {
        const uint32_t slot = atomicAdd(&r.eq, 1u);
        if (slot < kTieCap) smem.sel.tie_key[slot] = composite_key(raw, pos);
      }
    });
    __syncthreads();
    if (tx == 0) {
      smem.count_above = count_above + r.extra;
      smem.emit_counter = r.eq << 16;
    }
    __syncthreads();
  }

  // ---- selection ---------------------------------------------------------------------------

  // Prefix from the top over the histogram: lane L of warp w sums chunks j * 32 + L of
  // the warp's range (4 bins each, every LDS.128 of a warp contiguous), one packed shuffle scan
  // gives the lane suffixes, one barrier exchanges the warp totals, and the lane whose chunk holds
  // rank k re-reads its 4 bins. Publishes `pivot_bin` and `count_above`; whole CTA.
  SGL_DEVICE void find_pivot() {
    using vec_t = device::AlignedVector<uint32_t, 4>;
    constexpr uint32_t kVecsPerWarp = kNumBins / 4 / kNumWarps;
    constexpr uint32_t kChunks = kVecsPerWarp / 32;  // per lane: 2 or 1
    static_assert(kChunks == 1 || kChunks == 2);
    uint32_t local[kChunks], excl[kChunks], total[kChunks];
#pragma unroll
    for (uint32_t j = 0; j < kChunks; ++j) {
      vec_t h;
      h.load(smem.hist, warp_id * kVecsPerWarp + j * 32 + lane_id);
      local[j] = h[0] + h[1] + h[2] + h[3];
    }
    // all partial sums are < 2^16 (one row), so two chunks scan in one word
    const uint32_t packed = local[0] | (kChunks > 1 ? local[kChunks - 1] << 16 : 0u);
    const uint32_t inc = topk_cands::suffix_sum(packed);  // lanes >= L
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
    uint32_t above = 0;  // everything in the warps above this one
#pragma unroll
    for (uint32_t w = 0; w < kNumWarps; ++w) {
      if (w > warp_id) above += smem.warp_sums[w];
    }
    // chunk order inside the warp: j descending, then lanes descending; bins inside a chunk
    // descend from word 3 to word 0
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

  // Place the `quota` highest of the first `num` tie keys (num <= 32 * kSlots) at `ids[rank]`,
  // rank = number of higher keys. Lane L holds keys L and L + 32; warp w ranks targets w,
  // w + kNumWarps, ... with one ballot per held key. Padding keys are 0, below every real key.
  template <uint32_t kSlots>
  SGL_DEVICE void rank_ties(int32_t* ids, uint32_t num, uint32_t quota) {
    uint32_t held[kSlots];
#pragma unroll
    for (uint32_t s = 0; s < kSlots; ++s) {
      const uint32_t j = s * device::kWarpThreads + lane_id;
      held[s] = j < num ? smem.sel.tie_key[j] : 0;
    }
    constexpr uint32_t kTargets = host::div_ceil(kSlots * device::kWarpThreads, kNumWarps);
#pragma unroll
    for (uint32_t i = 0; i < kTargets; ++i) {
      const uint32_t t = i * kNumWarps + warp_id;
      if (t < num) {  // warp-uniform
        const uint32_t key = smem.sel.tie_key[t];
        uint32_t rank = 0;
#pragma unroll
        for (uint32_t s = 0; s < kSlots; ++s) {
          rank += __popc(__ballot_sync(device::warp::kFullMask, held[s] > key));
        }
        if (lane_id == 0 && rank < quota) ids[rank] = static_cast<int32_t>(0xFFFFu - (key & 0xFFFFu));
      }
    }
  }

  // Place the `quota` highest of `num` tie keys (64 < num <= kTieCap: one per thread) at `ids`,
  // any order and any copies of the k-th value. A bin of one value takes keys [0, quota); otherwise
  // a CTA radix select over the 16-bit order keys (2 rounds of 8 bits) finds the k-th value, the
  // higher keys are all taken and the copies of the k-th value claim the remaining slots. Whole CTA.
  SGL_DEVICE void radix_ties(int32_t* ids, uint32_t num, uint32_t quota) {
    static_assert(kTieCap <= kBlockSize && kBlockSize == 256);  // thread tx owns key tx and bin tx
    auto& r = smem.radix;
    const bool mine = tx < num;
    const uint32_t key = mine ? smem.sel.tie_key[tx] >> 16 : 0;  // the order key of the value
    const int32_t pos = mine ? static_cast<int32_t>(0xFFFFu - (smem.sel.tie_key[tx] & 0xFFFFu)) : 0;
    const uint32_t warp_min = __reduce_min_sync(device::warp::kFullMask, mine ? key : 0xFFFFu);
    const uint32_t warp_max = __reduce_max_sync(device::warp::kFullMask, key);
    if (lane_id == 0) r.value_min[warp_id] = warp_min, r.value_max[warp_id] = warp_max;
    r.hist[0][tx] = 0;
    if (tx == 0) r.counter = 0, r.eq_counter = 0;
    __syncthreads();
    uint32_t lo = 0xFFFFu, hi = 0;
#pragma unroll
    for (uint32_t w = 0; w < kNumWarps; ++w) {
      lo = min(lo, r.value_min[w]), hi = max(hi, r.value_max[w]);
    }
    if (lo == hi) {  // every tie holds the k-th value
      if (tx < quota) ids[tx] = pos;
      return;
    }
    bool active = mine;
    uint32_t remain = quota, total = num;
#pragma unroll
    for (uint32_t round = 0; round < 2; ++round) {
      const uint32_t shift = 8 - 8 * round;
      uint32_t* hist = r.hist[round];
      if (active) atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
      if (round == 0) r.hist[1][tx] = 0;
      __syncthreads();
      // bin tx: inclusive prefix from bin 0, so `total - prefix` keys sit in higher bins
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
        if (b > bin) ids[atomicAdd(&r.counter, 1u)] = pos;
        active = b == bin;
      }
    }
    // the survivors hold the k-th value: the first `remain` to claim a slot are taken
    if (active) {
      const uint32_t slot = atomicAdd(&r.eq_counter, 1u);
      if (slot < remain) ids[quota - remain + slot] = pos;
    }
  }

  // Order keys of this thread's 8 elements of the select_row step at row position `base` (one 16 B vector),
  // re-read from global memory; returns the mask of the elements inside the row.
  SGL_DEVICE uint32_t load_keys(uint32_t base, uint32_t (&keys)[kVecElems]) const {
    device::AlignedVector<uint32_t, 4> v;
    v.fill(0u);
    if (base + kVecElems * tx < n) v.load(row + base / 2, tx);
    uint32_t valid = 0;
#pragma unroll
    for (uint32_t e = 0; e < kVecElems; ++e) {
      keys[e] = order_key((v[e / 2] >> (16 * (e % 2))) & 0xFFFFu);
      valid |= static_cast<uint32_t>(base + kVecElems * tx + e < n) << e;
    }
    return valid;
  }

  // The k highest of the row's `n` scores into `ids` (any copies of the k-th value) for a pivot bin wider than the
  // tie buffer: radix_ties over the whole row, re-read from global memory each round. Whole CTA, after pass 2.
  SGL_DEVICE void select_row(int32_t* ids) {
    auto& r = smem.radix;
    uint32_t keys[kVecElems];
    uint32_t kth = 0, remain = kTopK, total = n;
    r.hist[0][tx] = 0, r.hist[1][tx] = 0;
    if (tx == 0) r.counter = 0;
    __syncthreads();
#pragma unroll 1
    for (uint32_t round = 0; round < 2; ++round) {
      const uint32_t shift = 8 - 8 * round;
      uint32_t* hist = r.hist[round];
      for (uint32_t base = 0; base < n; base += kRowStep) {
        const uint32_t valid = load_keys(base, keys);
#pragma unroll
        for (uint32_t e = 0; e < kVecElems; ++e) {
          // the key bits above `shift` must match the ones fixed by the earlier round
          const bool live = ((valid >> e) & 1u) && (round == 0 || (keys[e] >> (shift + 8)) == (kth >> (shift + 8)));
          if (live) atomicAdd(&hist[(keys[e] >> shift) & 0xFFu], 1u);
        }
      }
      __syncthreads();
      // bin tx: inclusive prefix from bin 0, so `total - prefix` keys sit in higher bins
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
      kth |= r.match[0] << shift;
      remain -= r.match[1];
      total = r.match[2];
    }
    // every higher key fills ids[0, k - remain), the first `remain` copies of kth the rest; one packed
    // (higher | copies << 16) reservation per warp per step
    for (uint32_t base = 0; base < n; base += kRowStep) {
      const uint32_t valid = load_keys(base, keys);
      uint32_t gt_mask = 0, eq_mask = 0;
#pragma unroll
      for (uint32_t e = 0; e < kVecElems; ++e) {
        gt_mask |= static_cast<uint32_t>(keys[e] > kth) << e;
        eq_mask |= static_cast<uint32_t>(keys[e] == kth) << e;
      }
      gt_mask &= valid, eq_mask &= valid;
      const uint32_t before = topk_cands::warp_reserve(__popc(gt_mask) | __popc(eq_mask) << 16, &r.counter, lane_id);
      const auto position = [&](uint32_t mask) {
        const uint32_t e = __ffs(mask) - 1;
        return static_cast<int32_t>(base + kVecElems * tx + e);
      };
      for (uint32_t slot = before & 0xFFFFu; gt_mask != 0; gt_mask &= gt_mask - 1, ++slot) {
        ids[slot] = position(gt_mask);
      }
      for (uint32_t slot = before >> 16; eq_mask != 0 && slot < remain; eq_mask &= eq_mask - 1, ++slot) {
        ids[kTopK - remain + slot] = position(eq_mask);
      }
    }
  }

  // Rank-k bin of a row with a finite T (every candidate >= T): log bins of y = score - T, which are finest
  // right above T, where the k-th value of a sampled threshold lies. Publishes the pivot and count_above and
  // collects the pivot bin into the tie buffer.
  SGL_DEVICE void select_log() {
    using namespace device;
    {  // T toward -inf to bf16 (the slab's T normally is a bf16 value already): y stays >= 0
      const uint32_t bits = __float_as_uint(thr);
      const uint32_t t16 = (bits >> 16) + ((bits >> 31) & ((bits & 0xFFFFu) != 0));
      thr_x2 = t16 * 0x10001u;
    }
    // ---- pass 1: histogram of y's high bits ----
    if (staged) {
      hist_staged();
    } else {
#pragma unroll
      for (uint32_t s = 0; s < kNumStages; ++s) {
        if (s >= num_stages) break;
        if (!packed) ptx::mbar_wait_parity(&smem.full_bar[s], 0);
        hist_stage<false>(s);
      }
    }
    __syncthreads();
    find_pivot();
    pivot = smem.pivot_bin;
    // ---- pass 2: emit the bins above the pivot, collect the pivot bin into the tie buffer ----
    // bin >= b <=> y >= the bf16 value with bits (b + kBinBase) << 1, except at the clamped ends:
    // every y is in a bin >= 0, none in a bin > the top
    const uint32_t edge_hi = pivot + 1 < kNumBins ? (pivot + 1 + kBinBase) << kBinShift : 0x7F80u;  // +inf
    const uint32_t edge_lo = pivot > 0 ? (pivot + kBinBase) << kBinShift : 0u;
    hi_x2 = edge_hi * 0x10001u, lo_x2 = edge_lo * 0x10001u;
    if (staged) {
      emit_staged();
      return;
    }
#pragma unroll
    for (uint32_t s = 0; s < kNumStages; ++s) {
      if (s >= num_stages) break;
      emit_stage<false>(s);
    }
  }

  // Rank-k bin of a T = -inf row (every key, a wide range of values): linear bins over the row's [min, max]
  // (a row of one value puts every key in bin 0), then as select_log.
  SGL_DEVICE void select_linear() {
    using namespace device;
    float lo = INFINITY, hi = -INFINITY;
    for (uint32_t s = 0; s < num_stages; ++s) {
      if (!packed) ptx::mbar_wait_parity(&smem.full_bar[s], 0);
      const uint32_t n_s = stage_len(s);
      for (uint32_t i = tx; i < n_s; i += kBlockSize) {
        const float v = __uint_as_float(((smem.data[s][i / 2] >> (16 * (i % 2))) & 0xFFFFu) << 16);
        lo = fminf(lo, v), hi = fmaxf(hi, v);
      }
    }
    lo = warp::reduce_min(lo), hi = warp::reduce_max(hi);
    if (lane_id == 0) smem.warp_min[warp_id] = lo, smem.warp_max[warp_id] = hi;
    __syncthreads();
    if (warp_id == 0) {
      lo = warp::reduce_min(lane_id < kNumWarps ? smem.warp_min[lane_id] : INFINITY);
      hi = warp::reduce_max(lane_id < kNumWarps ? smem.warp_max[lane_id] : -INFINITY);
      if (lane_id == 0) smem.row_min = lo, smem.row_max = hi;
    }
    __syncthreads();
    lo = smem.row_min, hi = smem.row_max;
    lin_scale = static_cast<float>(kNumBins) / (hi - lo);
    lin_bias = -lo * lin_scale;
#pragma unroll
    for (uint32_t s = 0; s < kNumStages; ++s) {
      if (s >= num_stages) break;
      hist_stage<true>(s);
    }
    __syncthreads();
    find_pivot();
    pivot = smem.pivot_bin;
#pragma unroll
    for (uint32_t s = 0; s < kNumStages; ++s) {
      if (s >= num_stages) break;
      emit_stage<true>(s);
    }
  }

  // ---- the kernel body ---------------------------------------------------------------------

  SGL_DEVICE void run(const TopKCandidatesBF16Params& params) {
    using namespace device;
    const auto bx = blockIdx.x;
    row = params.scores + bx * params.scores_stride;

    // ---- prologue: warp 0 owns the barriers and the bulk copies, the second warpgroup zeroes
    // the histogram ----
    if (warp_id == 0) {
      if (lane_id == 0) {  // one lane keeps init, fence and every bulk copy in program order
#pragma unroll
        for (uint32_t s = 0; s < kNumStages; ++s) {
          ptx::mbar_init(&smem.full_bar[s], 1);
        }
        ptx::mbar_init(&smem.spec_bar, 1);
        ptx::fence_proxy_async_shared();
        PDLWaitPrimary<true>();
        const int32_t layout = params.layout != nullptr ? params.layout[bx] : 0;  // in flight during the copies below
        if (spec_ok(params) && layout != 0) {  // layout-0 rows skip it (it would gate their stage 1 / 2 loads)
          const int32_t* const src = params.indices + bx * params.indices_stride;
          uint32_t* const dst = const_cast<uint32_t*>(stg());
          ptx::mbar_arrive_expect_tx(&smem.spec_bar, 4 * kSpecBanks * kSpecLen);
#pragma unroll
          for (uint32_t b = 0; b < kSpecBanks; ++b) {
            ptx::cp_async_bulk_g2s(
                dst + slot_base(b), src + b * (params.cap / kSpecBanks), 4 * kSpecLen, &smem.spec_bar);
          }
        }
        if (layout == 0) {  // stage 0 needs no count: the slab row always holds a full stage
          ptx::mbar_arrive_expect_tx(&smem.full_bar[0], kStageBytes);
          ptx::cp_async_bulk_g2s(smem.data[0], row, kStageBytes, &smem.full_bar[0]);
        }
      }
    } else if (warp_id == 1) {
      if (lane_id == 0) smem.emit_counter = 0;
      PDLWaitPrimary<true>();
      // the layout, T and the bank meta load together (meta is unused on a layout-0 row)
      const int32_t layout = params.layout != nullptr ? params.layout[bx] : 0;
      const float t = params.thr[bx];
      const int32_t* const meta = params.meta + bx * 16;
      const uint32_t m = params.layout != nullptr && lane_id < 11 ? static_cast<uint32_t>(meta[lane_id]) : 0u;
      if (lane_id == 0) smem.layout = layout;
      if (layout != 0) {
        // banked row: lane s < 9 owns segment s (banks, then the spill zone)
        const uint32_t bank_cap = __shfl_sync(0xffffffffu, m, 9), banks = __shfl_sync(0xffffffffu, m, 10);
        const uint32_t c = (lane_id < banks && lane_id < 8) || lane_id == 8 ? m : 0u;
        const uint32_t n_row = __reduce_add_sync(0xffffffffu, c);
        const uint32_t c_max = __reduce_max_sync(0xffffffffu, lane_id < 8 ? c : 0u);
        const bool st = spec_ok(params) && layout == 1 && n_row > kTopK && t != -INFINITY && banks == kSpecBanks &&
                        bank_cap == params.cap / kSpecBanks && __shfl_sync(0xffffffffu, c, 8) == 0 && c_max <= kSlotCap;
        if (lane_id < kSpecBanks) smem.slot_cnt[lane_id] = c;
        static_assert(kSpecLen == 64 * kVecElems);  // group 1 <=> a second copy
        if (lane_id == 0) smem.staged = (st ? 1u : 0u) | (c_max > kSpecLen ? 2u : 0u);
        if (lane_id == 9) smem.seg[9][0] = n_row;
        if (!st) {         // the segment table (staged rows do not use it)
          uint32_t e = c;  // inclusive prefix sum of the entries
#pragma unroll
          for (uint32_t d = 1; d < 16; d *= 2) {
            const uint32_t e_up = __shfl_up_sync(0xffffffffu, e, d);
            if (lane_id >= d) e += e_up;
          }
          const uint32_t nonempty = __ballot_sync(0xffffffffu, c > 0);
          const uint32_t start = (lane_id < 8 ? lane_id : banks) * bank_cap;
          if (lane_id < 10) {
            smem.seg[lane_id][0] = e - c;
            smem.seg[lane_id][1] = start - (e - c);  // slab position - logical position inside the segment
            smem.seg[lane_id][2] = start;
            smem.seg[lane_id][3] = 0;
          }
          if (lane_id == 0) smem.num_segs = 32 - __clz(nonempty);
        }
      }
    } else if (warp_id >= 4) {
      // 8-byte stores: STS.128 does not reach the full shared-memory store bandwidth
      AlignedVector<uint32_t, 2> zeros;
      zeros.fill(0);
      static_loop<sizeof(smem.hist) / 8, kBlockSize - 128>(tx - 128, [&](uint32_t i) { zeros.store(smem.hist, i); });
    }
    // every thread loads the per-row scalars itself; the loads overlap the barrier below
    PDLWaitPrimary<true>();
    n = min(static_cast<uint32_t>(params.count[bx]), params.cap);
    thr = params.thr[bx];
    const int32_t off = params.out_offsets != nullptr ? params.out_offsets[bx] : 0;
    __syncthreads();
    const int32_t layout = smem.layout;
    if (layout != 0) n = smem.seg[9][0];

    const auto indices_row = params.indices + bx * params.indices_stride;
    packed = layout != 0;
    wide = layout == 2;
    const uint32_t idx_mask = wide ? 0xFFFFFFFFu : 0xFFFFu;
    const auto out = params.out + bx * params.out_stride;
    // a T = -inf row holds every key of the row in key order: position t is key t, the index slab is not read
    const bool identity = thr == -INFINITY && !packed;
    staged = packed && (smem.staged & 1u) != 0;
    two_groups = (smem.staged & 2u) != 0;
    {
      const uint32_t slot = (tx >> 2) & 3u, rel = ((tx >> 4) * 4 + (tx & 3u)) * kVecElems;
      spec_p = slot_base(slot) + rel;
      spec_left = static_cast<int32_t>(smem.slot_cnt[slot]) - static_cast<int32_t>(rel);
    }
    const uint32_t lim = staged ? kSpecEntries : n;  // positions of the selection
    uint16_t* const dst = reinterpret_cast<uint16_t*>(&smem.data[0][0]);
    if (staged && two_groups) {  // the rest of the banks past kSpecLen (the barriers are initialized by now)
      if (warp_id == 0 && lane_id == 0) {
        uint32_t bytes = 0;
#pragma unroll
        for (uint32_t b = 0; b < kSpecBanks; ++b) {
          bytes += smem.slot_cnt[b] > kSpecLen ? (smem.slot_cnt[b] - kSpecLen + 3) / 4 * 16 : 0u;
        }
        ptx::mbar_arrive_expect_tx(&smem.full_bar[1], bytes);
#pragma unroll
        for (uint32_t b = 0; b < kSpecBanks; ++b) {
          const uint32_t c = smem.slot_cnt[b];
          if (c > kSpecLen) {
            ptx::cp_async_bulk_g2s(
                const_cast<uint32_t*>(stg()) + slot_base(b) + kSpecLen,
                indices_row + b * (params.cap / kSpecBanks) + kSpecLen,
                (c - kSpecLen + 3) / 4 * 16,
                &smem.full_bar[1]);
          }
        }
      }
      ptx::mbar_wait_parity(&smem.full_bar[1], 0);
    }
    // a banked row uses the copy or overwrites its slots (convert): wait for it here
    if (spec_ok(params) && packed) ptx::mbar_wait_parity(&smem.spec_bar, 0);
    if (n <= kTopK) {    // every candidate is selected, -1 past the row
      uint32_t seg = 0;  // banked rows: the segment of t (t rises along the loop)
      static_loop<kTopK, kBlockSize>(tx, [&](uint32_t t) {
        int32_t v = -1;
        if (t < n) {
          if (packed) {
            while (t >= smem.seg[seg + 1][0]) {
              ++seg;
            }
            v = (indices_row[smem.seg[seg][2] + (t - smem.seg[seg][0])] & idx_mask) + off;
          } else {
            v = (identity ? static_cast<int32_t>(t) : indices_row[t]) + off;
          }
        }
        out[t] = v;
      });
      if (tx == 0 && !packed) {
        ptx::mbar_wait_parity(&smem.full_bar[0], 0);  // no CTA exits with a copy in flight
        if (spec_ok(params) && packed) ptx::mbar_wait_parity(&smem.spec_bar, 0);
      }
      return PDLTriggerSecondary<true>();
    }
    num_stages = div_ceil(n, kStageElems);
    __builtin_assume(num_stages == 1 || num_stages == 2 || num_stages == 3);
    const bool is_issuer = warp_id == 0 && lane_id == 0;
    if (staged) {
    } else if (packed) {
      // wide rows gather their indices from the banks at the end: warm them in L2 meanwhile, one lane per segment
      if (wide && warp_id == 0 && lane_id < smem.num_segs) {
        const uint32_t cnt = smem.seg[lane_id + 1][0] - smem.seg[lane_id][0];
        if (cnt > 0) ptx::cp_async_bulk_prefetch_l2(indices_row + smem.seg[lane_id][2], (cnt * 4 + 15) / 16 * 16);
      }
      convert_banked(dst, n, indices_row);
      __syncthreads();
    } else if (is_issuer) {
      // stages 1, 2 overlap the slots, and no CTA exits with a copy in flight
      if (spec_ok(params) && packed) ptx::mbar_wait_parity(&smem.spec_bar, 0);
      for (uint32_t s = 1; s < num_stages; ++s) {
        load_stage(s);
      }
      // the end gathers from the index slab: warm it in L2 meanwhile
      if (!identity) ptx::cp_async_bulk_prefetch_l2(indices_row, (n * 4 + 15) / 16 * 16);
    }

    if (thr == -INFINITY) {
      select_linear();
    } else {
      select_log();
    }

    PDLTriggerSecondary<true>();
    __syncthreads();
    if ((smem.emit_counter >> 16) > kTieCap) {  // the pivot bin overflowed the tie buffer (CTA-uniform)
      if (thr == -INFINITY) {
        refine_pivot<true>();
      } else {
        refine_pivot<false>();
      }
    }
    const uint32_t count_above = smem.count_above;
    const uint32_t quota = kTopK - count_above;  // taken from the pivot bin, >= 1

    // ---- rank the rank-k bin by value ----
    // the pivot bin's population, >= quota
    const uint32_t num_ties = smem.emit_counter >> 16;
    int32_t* const tie_ids = smem.sel.ids + count_above;
    if (num_ties > kTieCap) {
      select_row(smem.sel.ids);
    } else if (num_ties == quota) {  // every tie is taken
      if (tx < num_ties) tie_ids[tx] = static_cast<int32_t>(0xFFFFu - (smem.sel.tie_key[tx] & 0xFFFFu));
    } else if (num_ties <= kWarpThreads) {
      rank_ties<1>(tie_ids, num_ties, quota);
    } else if (num_ties <= 2 * kWarpThreads) {
      rank_ties<2>(tie_ids, num_ties, quota);
    } else {
      radix_ties(tie_ids, num_ties, quota);
    }
    __syncthreads();

    // ---- gather: quads of selected positions -> key indices (+ offset) -> out ----
    constexpr uint32_t kQuads = kTopK / 4;
    constexpr uint32_t kPerThread = host::div_ceil(kQuads, kBlockSize);
    AlignedVector<int32_t, 4> res[kPerThread];
    // one copy per row kind, so the index loads of a sampled row stay unconditional (all in flight before a store)
    // kMode: 0 identity (T = -inf layout-0 row), 1 layout 0, 2 staged, 3 banked via the segment table;
    // banked rows read the segment table once into registers ({first, offset} of segments 1..9; segments past
    // num_segs start at n, so the unconditional compares give phys())
    uint2 segt[9];
    const auto gather = [&](auto mode_t) {
      constexpr int kMode = decltype(mode_t)::value;
      if constexpr (kMode == 3) {
#pragma unroll
        for (uint32_t s = 0; s < 9; ++s) {
          segt[s] = *reinterpret_cast<const uint2*>(&smem.seg[s + 1][0]);
        }
      }
      const auto phys_r = [&](uint32_t e) {
        uint32_t o = 0;
#pragma unroll
        for (uint32_t s = 0; s < 9; ++s) {
          o = e >= segt[s].x ? segt[s].y : o;
        }
        return e + o;
      };
#pragma unroll
      for (uint32_t r = 0; r < kPerThread; ++r) {  // every load in flight before the first store
        const uint32_t q4 = r * kBlockSize + tx;
        if (q4 < kQuads) {
          AlignedVector<int32_t, 4> ids;
          ids.load(smem.sel.ids, q4);
#pragma unroll
          for (uint32_t i = 0; i < 4; ++i) {
            // unsigned compare: an id outside the row (negative included) never reaches the gather
            const auto id = static_cast<uint32_t>(ids[i]);
            res[r][i] = id < lim ? (kMode == 0   ? static_cast<int32_t>(id)
                                    : kMode == 1 ? indices_row[id]
                                    : kMode == 2 ? static_cast<int32_t>(stg()[id] & 0xFFFFu)
                                                 : static_cast<int32_t>(indices_row[phys_r(id)] & idx_mask)) +
                                       off
                                 : -1;
          }
        }
      }
    };
    if (staged) {
      gather(std::integral_constant<int, 2>{});
    } else if (packed) {
      gather(std::integral_constant<int, 3>{});
    } else if (identity) {
      gather(std::integral_constant<int, 0>{});
    } else {
      gather(std::integral_constant<int, 1>{});
    }
#pragma unroll
    for (uint32_t r = 0; r < kPerThread; ++r) {
      const uint32_t q4 = r * kBlockSize + tx;
      if (q4 < kQuads) res[r].store(out, q4);
    }
  }
};

template <typename Impl>
__global__ __launch_bounds__(Impl::kBlockSize, Impl::kOccupancy)  //
    void topk_candidates_bf16_kernel(const __grid_constant__ TopKCandidatesBF16Params params) {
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
      .thr_x2 = 0,
      .num_stages = 0,
      .pivot = 0,
      .hi_x2 = 0,
      .lo_x2 = 0,
      .lin_scale = 0.0f,
      .lin_bias = 0.0f,
      .packed = false,
      .wide = false,
      .staged = false,
      .two_groups = false,
      .spec_p = 0,
      .spec_left = 0,
  };
  impl.run(params);
}

template <uint32_t kTopK>
struct TopKCandidatesBF16Kernel {
  using C = TopKCandidatesBF16Impl<kTopK>;
  static constexpr auto kernel = topk_candidates_bf16_kernel<C>;

  static void
  run(const tvm::ffi::TensorView scores,
      const tvm::ffi::TensorView indices,
      const tvm::ffi::TensorView count,
      const tvm::ffi::Optional<tvm::ffi::TensorView> layout,
      const tvm::ffi::Optional<tvm::ffi::TensorView> meta,
      const tvm::ffi::TensorView thr,
      const tvm::ffi::Optional<tvm::ffi::TensorView> out_offsets,
      const tvm::ffi::TensorView out) {
    using namespace host;
    auto R = SymbolicSize{"rows"};
    auto L = SymbolicSize{"cap"};
    auto S = SymbolicSize{"scores_stride"};
    auto SI = SymbolicSize{"indices_stride"};
    auto O = SymbolicSize{"out_stride"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({R, L})  // scores
        .with_strides({S, 1})
        .with_dtype<bf16_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(scores);
    TensorMatcher({R, L})  // indices
        .with_strides({SI, 1})
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(indices);
    TensorMatcher({R})  // count
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(count);
    CHECK_HOST(layout.has_value() == meta.has_value()) << "layout and meta come together";
    TensorMatcher({R})  // thr
        .with_dtype<fp32_t>()
        .with_device(device_)
        .verify(thr);
    TensorMatcher({R, kTopK})  // out
        .with_strides({O, 1})
        .with_dtype<int32_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(out);
    // stage 0 is copied whole whatever the count, and every copy is 16 B granular
    CHECK_HOST(L.unwrap() >= C::kStageElems && L.unwrap() <= C::kMaxCands && L.unwrap() % 8 == 0 && S.unwrap() % 8 == 0)
        << "cap must be in [" << C::kStageElems << ", " << C::kMaxCands << "], rows 16-byte aligned";
    auto params = TopKCandidatesBF16Params{
        .scores = static_cast<const uint32_t*>(scores.data_ptr()),
        .indices = static_cast<const int32_t*>(indices.data_ptr()),
        .count = static_cast<const int32_t*>(count.data_ptr()),
        .layout = nullptr,
        .meta = nullptr,
        .thr = static_cast<const float*>(thr.data_ptr()),
        .out_offsets = nullptr,
        .out = static_cast<int32_t*>(out.data_ptr()),
        .scores_stride = S.unwrap() / 2,
        .indices_stride = SI.unwrap(),
        .out_stride = O.unwrap(),
        .cap = static_cast<uint32_t>(L.unwrap()),
    };
    if (layout.has_value()) {
      TensorMatcher({R})  // layout
          .with_dtype<int32_t>()
          .with_device(device_)
          .verify(layout.value());
      TensorMatcher({R, 16})  // meta
          .with_dtype<int32_t>()
          .with_device(device_)
          .verify(meta.value());
      params.layout = static_cast<const int32_t*>(layout.value().data_ptr());
      params.meta = static_cast<const int32_t*>(meta.value().data_ptr());
    }
    if (out_offsets.has_value()) {
      TensorMatcher({R})  // out_offsets
          .with_dtype<int32_t>()
          .with_device(device_)
          .verify(out_offsets.value());
      params.out_offsets = static_cast<const int32_t*>(out_offsets.value().data_ptr());
    }
    if (R.unwrap() == 0) return;
    const auto device = device_.unwrap();
    runtime::set_max_dynamic_smem_per_device<kernel>(device, C::kSmemBytes);
    LaunchKernel(static_cast<uint32_t>(R.unwrap()), C::kBlockSize, device, C::kSmemBytes)
        .config({.use_pdl = true})(kernel, params);
  }
};

}  // namespace sglang
