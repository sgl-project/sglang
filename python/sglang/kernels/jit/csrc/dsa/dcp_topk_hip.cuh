// DCP sparse-attention top-2048 on AMD (wave64), one 1024-thread block per query row.
//
// Local: rank r's indexer logits row (only its first length entries are scores) -> its top-2048
// fp32 scores, and their global positions i * world + r kept on the rank (-1 padded). Global: the
// all-gathered scores of every rank -> the global top-2048, of which a rank emits only its own
// winners, as KV slots through the page table. The global top-k of the union is the top-k of the
// per-rank top-k sets, so both steps are exact; every rank selects over the same gathered scores
// with the same tie order, so the ranks' winners are disjoint and together form that one set.
//
// Selection is an exact radix select on key - row_min (key = order-preserving uint32 of the score):
// the digits start at the highest bit that varies within the row, so scores sharing an exponent
// still spread over the histogram instead of contending for a few LDS bins. Ties at the threshold
// resolve in a fixed thread order (deterministic, not by position). Lengths are read on the device,
// so one launch serves every row length under graph replay.
//
// The local kernels read a row once and keep it resident (registers, then an LDS column), search the
// digits over the whole row only while the threshold bin is larger than a small LDS list, finish the
// search on that list, and write the winners from one bit per key instead of a second walk over the
// row (select_local). The digits, the threshold and the order of the outputs are select_threshold's
// and emit_selected's.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

namespace dcp_topk_hip_detail {

constexpr int kThreads = 1024;
constexpr int kWaves = kThreads / 64;
constexpr int kTopK = 2048;
constexpr int kDigitBits = 11;
constexpr int kBins = 1 << kDigitBits;
// -inf: a padded score loses to every real one
constexpr uint32_t kNegInfBits = 0xFF800000u;

struct Smem {
  uint32_t hist[2][kBins];
  uint32_t wave_sum[kWaves];
  uint32_t wave_min[kWaves];
  uint32_t wave_max[kWaves];
  uint32_t wave_cnt[kWaves];
  uint32_t wave_sum_b[kWaves];  // emit's second count: wave_cnt may still be read when the search returns early
  uint32_t pick[3];
};

// Larger float -> larger key; NaNs with the sign bit set sort below -inf.
SGL_DEVICE uint32_t ordered_key(float x) {
  const uint32_t b = __float_as_uint(x);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

SGL_DEVICE uint32_t key_to_bits(uint32_t k) {
  return (k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k;
}

// u >> shift for shift in [0, 32].
SGL_DEVICE uint32_t high_bits(uint32_t u, int shift) {
  return shift >= 32 ? 0u : (u >> shift);
}

// Barrier for LDS hand-offs only: __syncthreads() would also drain outstanding global loads.
SGL_DEVICE void lds_barrier() {
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

// Data-parallel primitives (DPP): lane i takes another lane's register directly, a plain ALU operation,
// where a shuffle (ds_bpermute) is a trip through the LDS pipeline that the wave waits for. Rows are
// the four 16-lane groups of a wave. Only for code that every lane of the wave executes.
constexpr int kDppRowShr = 0x110;   // + o: lane i takes lane i - o of its row; the first o lanes keep `old`
constexpr int kDppRowRor = 0x120;   // + o: lane i takes lane (i - o) mod 16 of its row
constexpr int kDppBcast15 = 0x142;  // the rows in row_mask take lane 15 of the row before them
constexpr int kDppBcast31 = 0x143;  // the rows in row_mask take lane 31

#define SGL_DPP(old, v, ctrl, row_mask) \
  static_cast<uint32_t>(                \
      __builtin_amdgcn_update_dpp(static_cast<int>(old), static_cast<int>(v), ctrl, row_mask, 0xF, false))

// Inclusive scan of v over the wave's lanes under OP (identity `id`): four steps inside each row, then
// the rows' last lanes carried across. With the identity as `old` each step is one instruction.
#define SGL_WAVE_SCAN(v, id, OP)                    \
  do {                                              \
    v = OP(v, SGL_DPP(id, v, kDppRowShr + 1, 0xF)); \
    v = OP(v, SGL_DPP(id, v, kDppRowShr + 2, 0xF)); \
    v = OP(v, SGL_DPP(id, v, kDppRowShr + 4, 0xF)); \
    v = OP(v, SGL_DPP(id, v, kDppRowShr + 8, 0xF)); \
    v = OP(v, SGL_DPP(id, v, kDppBcast15, 0xA));    \
    v = OP(v, SGL_DPP(id, v, kDppBcast31, 0xC));    \
  } while (0)

// Every lane gets OP over the 16 lanes of its row (a rotation gives every lane a source).
#define SGL_ROW_ALL(v, id, OP)                      \
  do {                                              \
    v = OP(v, SGL_DPP(id, v, kDppRowRor + 1, 0xF)); \
    v = OP(v, SGL_DPP(id, v, kDppRowRor + 2, 0xF)); \
    v = OP(v, SGL_DPP(id, v, kDppRowRor + 4, 0xF)); \
    v = OP(v, SGL_DPP(id, v, kDppRowRor + 8, 0xF)); \
  } while (0)

// The first lane's value, as a scalar: for values every lane holds alike.
SGL_DEVICE uint32_t first_lane(uint32_t v) {
  return static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(v)));
}

SGL_DEVICE uint32_t op_add(uint32_t a, uint32_t b) {
  return a + b;
}
SGL_DEVICE uint32_t op_min(uint32_t a, uint32_t b) {
  return min(a, b);
}
SGL_DEVICE uint32_t op_max(uint32_t a, uint32_t b) {
  return max(a, b);
}

// The wave's min / max / sum, valid in lane 63 only.
SGL_DEVICE uint32_t wave_min(uint32_t v) {
  SGL_WAVE_SCAN(v, 0xFFFFFFFFu, op_min);
  return v;
}

SGL_DEVICE uint32_t wave_max(uint32_t v) {
  SGL_WAVE_SCAN(v, 0u, op_max);
  return v;
}

SGL_DEVICE uint32_t wave_sum(uint32_t v) {
  SGL_WAVE_SCAN(v, 0u, op_add);
  return v;
}

// Min / max / sum of an array with one entry per wave, in every lane: lane l fetches wave l & 15's entry
// and each row reduces its 16.
SGL_DEVICE uint32_t waves_min(const uint32_t* a) {
  uint32_t v = a[threadIdx.x & 15];
  SGL_ROW_ALL(v, 0xFFFFFFFFu, op_min);
  return v;
}

SGL_DEVICE uint32_t waves_max(const uint32_t* a) {
  uint32_t v = a[threadIdx.x & 15];
  SGL_ROW_ALL(v, 0u, op_max);
  return v;
}

SGL_DEVICE uint32_t waves_sum(const uint32_t* a) {
  uint32_t v = a[threadIdx.x & 15];
  SGL_ROW_ALL(v, 0u, op_add);
  return v;
}

// Sum of sums[w] over the waves w before this thread's (and, with `total`, over all the waves). Lane l
// fetches wave l & 15's entry and a 16-lane reduction adds them up: a few register moves on one LDS
// read cost less here than every thread reading all kWaves entries and masking them one by one.
SGL_DEVICE uint32_t waves_before(const uint32_t* sums, uint32_t* total = nullptr) {
  static_assert(kWaves == 16, "one entry per lane of a 16-lane group");
  const int w = threadIdx.x & 15;
  const int wave = threadIdx.x >> 6;
  const uint32_t v = sums[w];
  uint32_t before = w < wave ? v : 0u;
  SGL_ROW_ALL(before, 0u, op_add);
  if (total != nullptr) {
    uint32_t all = v;
    SGL_ROW_ALL(all, 0u, op_add);
    *total = all;
  }
  return before;
}

// Inclusive scan of one value per thread over the block, in thread order; *excl gets the exclusive prefix.
SGL_DEVICE uint32_t block_inclusive_scan(uint32_t v, Smem& sm, uint32_t* excl) {
  const int lane = threadIdx.x & 63;
  const int wave = threadIdx.x >> 6;
  uint32_t x = v;
  SGL_WAVE_SCAN(x, 0u, op_add);
  if (lane == 63) sm.wave_sum[wave] = x;
  lds_barrier();
  const uint32_t base = waves_before(sm.wave_sum);
  *excl = base + x - v;
  return base + x;
}

// Keys below which the two counts of block_exclusive_scan2 share one 32-bit word: the first totals at
// most kTopK (12 bits), the second at most the key count (20 bits).
constexpr int kPackedScanBits = 20;
static_assert(kTopK < (1 << (32 - kPackedScanBits)), "the selected count must fit above the packed key count");

// Exclusive scans of two counts at once; totals in *ta, *tb. `packed` promises totals below
// 2^(32 - kPackedScanBits) for a and 2^kPackedScanBits for b: both then ride one 32-bit scan, half the
// shuffles of the general 64-bit one (one pass over the waves either way).
SGL_DEVICE void block_exclusive_scan2(
    uint32_t a, uint32_t b, Smem& sm, uint32_t* oa, uint32_t* ob, uint32_t* ta, uint32_t* tb, bool packed = false) {
  const int lane = threadIdx.x & 63;
  const int wave = threadIdx.x >> 6;
  if (packed) {
    const uint32_t low = (1u << kPackedScanBits) - 1u;
    const uint32_t pv = (a << kPackedScanBits) | b;
    uint32_t px = pv;
    SGL_WAVE_SCAN(px, 0u, op_add);
    if (lane == 63) sm.wave_sum[wave] = px;
    lds_barrier();
    uint32_t sum;
    const uint32_t ex = waves_before(sm.wave_sum, &sum) + px - pv;
    *oa = ex >> kPackedScanBits;
    *ob = ex & low;
    *ta = sum >> kPackedScanBits;
    *tb = sum & low;
    return;
  }
  uint64_t v = (static_cast<uint64_t>(a) << 32) | b;
  uint64_t x = v;
#pragma unroll
  for (int o = 1; o < 64; o <<= 1) {
    const uint64_t y = __shfl_up(x, o);
    if (lane >= o) x += y;
  }
  if (lane == 63) {
    sm.wave_sum[wave] = static_cast<uint32_t>(x >> 32);
    sm.wave_sum_b[wave] = static_cast<uint32_t>(x);
  }
  lds_barrier();
  uint32_t base_a = 0, base_b = 0, sum_a = 0, sum_b = 0;
#pragma unroll
  for (int w = 0; w < kWaves; ++w) {
    const uint32_t s_a = sm.wave_sum[w], s_b = sm.wave_sum_b[w];
    base_a += w < wave ? s_a : 0u;
    base_b += w < wave ? s_b : 0u;
    sum_a += s_a;
    sum_b += s_b;
  }
  const uint64_t ex = x - v;
  *oa = base_a + static_cast<uint32_t>(ex >> 32);
  *ob = base_b + static_cast<uint32_t>(ex);
  *ta = sum_a;
  *tb = sum_b;
}

// The digit whose descending suffix count first reaches `remaining`, by the whole block: thread t owns
// bins kBins-1-2t and kBins-2-2t. A narrower digit leaves the histogram zero above its bins, so the pairs
// are counted down from kBins whatever the digit width: two unconditional reads per thread instead of
// two guarded ones. Writes pick = {digit, count above it, count in it}; the caller barriers.
SGL_DEVICE void pick_digit(const uint32_t* hist, Smem& sm, uint32_t remaining) {
  static_assert(kBins == 2 * kThreads, "two bins per thread, read unguarded");
  const int hi = kBins - 1 - 2 * static_cast<int>(threadIdx.x);
  const uint32_t c_lo = hist[hi - 1];
  const uint32_t c_hi = hist[hi];
  uint32_t excl;
  const uint32_t incl = block_inclusive_scan(c_hi + c_lo, sm, &excl);
  if (excl < remaining && incl >= remaining) {
    if (excl + c_hi >= remaining) {
      sm.pick[0] = hi;
      sm.pick[1] = excl;
      sm.pick[2] = c_hi;
    } else {
      sm.pick[0] = hi - 1;
      sm.pick[1] = excl + c_hi;
      sm.pick[2] = c_lo;
    }
  }
}

struct Threshold {
  uint32_t kmin;
  int shift;
  uint32_t prefix;
  uint32_t remaining;
};

struct KeyRange {
  uint32_t lo;
  uint32_t hi;
  uint32_t cnt;
};

// Min, max and count of the valid keys over the block. Also zeroes hist[0] for
// descend_threshold: the barrier inside retires it.
template <class Keys>
SGL_DEVICE KeyRange reduce_key_range(Keys& keys, Smem& sm) {
  const int tid = threadIdx.x;
  const int lane = tid & 63;
  const int wave = tid >> 6;
  uint32_t lo = 0xFFFFFFFFu, hi = 0, cnt = 0;
  keys.range(lo, hi, cnt);
  lo = wave_min(lo);
  hi = wave_max(hi);
  cnt = wave_sum(cnt);
  if (lane == 63) {
    sm.wave_min[wave] = lo;
    sm.wave_max[wave] = hi;
    sm.wave_cnt[wave] = cnt;
  }
  for (int b = tid; b < kBins; b += kThreads)
    sm.hist[0][b] = 0;
  lds_barrier();
  return KeyRange{waves_min(sm.wave_min), waves_max(sm.wave_max), waves_sum(sm.wave_cnt)};
}

// The radix descent of select_threshold over a key range that may cover more keys than
// `keys` enumerates (r.lo below every key, r.cnt the full count): the result is that of the
// full set whenever the omitted keys fall below threshold_floor of it. hist[0] must be zero
// behind a barrier.
template <class Keys>
SGL_DEVICE Threshold descend_threshold(Keys& keys, const KeyRange& r, Smem& sm) {
  const int tid = threadIdx.x;
  Threshold t{r.lo, 32, 0u, min(r.cnt, static_cast<uint32_t>(kTopK))};
  if (r.cnt <= static_cast<uint32_t>(kTopK)) return t;

  const uint32_t range = r.hi - r.lo;
  t.shift = range == 0 ? 0 : 32 - __clz(range);
  for (int pass = 0; t.shift > 0; ++pass) {
    const int width = min(kDigitBits, t.shift);
    const int s = t.shift - width;
    uint32_t* hist = sm.hist[pass & 1];
    // the next pass's buffer was last read by the previous pass's pick, which two barriers retired
    for (int b = tid; b < kBins; b += kThreads)
      sm.hist[(pass + 1) & 1][b] = 0;
    if (pass == 0) {
      // every key is under the empty prefix, and key - kmin <= range < 2^shift keeps the digit in range
      keys.for_each([&](uint32_t k, int) { atomicAdd(&hist[(k - t.kmin) >> s], 1u); });
    } else {
      // the keys under the prefix are the 2^shift keys from klo up (shift < 32 after the first pass):
      // one subtract and one unsigned compare per key, and the difference is the digit's source
      const uint32_t klo = t.kmin + (t.prefix << t.shift);
      const uint32_t span = 1u << t.shift;
      keys.for_each([&](uint32_t k, int) {
        const uint32_t d = k - klo;
        if (d < span) atomicAdd(&hist[d >> s], 1u);
      });
    }
    lds_barrier();
    pick_digit(hist, sm, t.remaining);
    lds_barrier();
    const uint32_t digit = sm.pick[0];
    const uint32_t above = sm.pick[1];
    const uint32_t in_digit = sm.pick[2];
    t.prefix = (t.prefix << width) | digit;
    t.remaining -= above;
    t.shift = s;
    // the threshold bin holds exactly the keys still needed: take it whole
    if (in_digit == t.remaining || s == 0) break;
  }
  return t;
}

// The smallest key at threshold t: keys below it are neither above nor at it, and no pass of
// the descent counted them in a bin it chose.
SGL_DEVICE uint32_t threshold_floor(const Threshold& t) {
  return t.shift >= 32 ? t.kmin : t.kmin + (t.prefix << t.shift);
}

// Top-kTopK set of the valid keys `keys.for_each` enumerates: keys whose high_bits(key - kmin,
// shift) exceed `prefix` are in, and the first `remaining` keys equal to it complete the set.
// With at most kTopK valid keys every key is in (shift 32, prefix 0).
template <class Keys>
SGL_DEVICE Threshold select_threshold(Keys& keys, uint32_t& nvalid, Smem& sm) {
  const KeyRange r = reduce_key_range(keys, sm);
  nvalid = r.cnt;
  return descend_threshold(keys, r, sm);
}

// Writes slot e < min(nvalid, kTopK) of the selected set through emit(e, key, id) and pads the rest
// through pad(e).
template <class Keys, class Emit, class Pad>
SGL_DEVICE void emit_selected(Keys& keys, const Threshold& t, uint32_t nvalid, Smem& sm, Emit emit, Pad pad) {
  uint32_t greater = 0, equal = 0;
  keys.for_each([&](uint32_t k, int) {
    const uint32_t m = high_bits(k - t.kmin, t.shift);
    greater += m > t.prefix;
    equal += m == t.prefix;
  });
  uint32_t total_greater, total_equal, og, oe;
  // at most kTopK keys are above the threshold, and no count exceeds nvalid
  block_exclusive_scan2(greater, equal, sm, &og, &oe, &total_greater, &total_equal, nvalid < (1u << kPackedScanBits));
  keys.for_each([&](uint32_t k, int id) {
    const uint32_t m = high_bits(k - t.kmin, t.shift);
    if (m > t.prefix) {
      emit(og++, k, id);
    } else if (m == t.prefix) {
      if (oe < t.remaining) emit(total_greater + oe, k, id);
      ++oe;
    }
  });
  const int filled = static_cast<int>(min(nvalid, static_cast<uint32_t>(kTopK)));
  for (int e = filled + static_cast<int>(threadIdx.x); e < kTopK; e += kThreads)
    pad(e);
}

// The first n scores of a logits row, read from global memory once. Thread t owns indices
// j * kThreads + t (slot j). Slots below full = n / kThreads are whole: every thread has a key there,
// so walks over them need no per-thread test. The first kReg whole slots stay in registers (more
// than kPer + kPer / 2 spill on gfx950), the next kLds in a thread-owned LDS column, and only rows
// longer than (kReg + kLds) * kThreads re-read their tail per walk. The last, partial slot of a
// resident row has its own register. The row's key range is reduced during that one read. Loads are
// clamped into the row instead of being branched around, so a thread has its loads in flight before
// it waits for the first; a clamped load re-reads a key of the row, which leaves the range as it is.
template <int kPer>
struct RowKeys {
  static constexpr int kReg = kPer + kPer / 2;
  static constexpr int kLds = kPer + kPer / 2;
  static constexpr int kGroup = 8;
  static_assert(kLds % kGroup == 0, "the LDS column is filled in whole load groups");
  uint32_t key[kReg];
  uint32_t part;  // slot `full` of a resident row: valid on threads below n % kThreads
  const float* s;
  uint32_t* spill;  // LDS, [kLds][kThreads]
  int n;
  int full;
  uint32_t lo, hi;  // this thread's key range

  // ordered_key in three operations: the sign, spread over the word, flips the bits below it
  static SGL_DEVICE uint32_t to_key(float x) {
    const int32_t b = static_cast<int32_t>(__float_as_uint(x));
    return static_cast<uint32_t>(b ^ ((b >> 31) | static_cast<int32_t>(0x80000000u)));
  }

  // Loads of the LDS column from load group G on: only the groups the row reaches.
  template <int G>
  SGL_DEVICE void column_loads(float* w, int tid) const {
    if constexpr (G < kLds) {
      if (kReg + G < full) {
#pragma unroll
        for (int u = 0; u < kGroup; ++u)
          w[G + u] = (s + min(kReg + G + u, full - 1) * kThreads)[tid];
        column_loads<G + kGroup>(w, tid);
      }
    }
  }

  // Their keys go to the column from slot J on, up to the row's last whole slot.
  template <int J>
  SGL_DEVICE void column_stores(const float* w, int tid, uint32_t& l, uint32_t& h) {
    if constexpr (J < kLds) {
      if (kReg + J < full) {
        const uint32_t k = to_key(w[J]);
        spill[J * kThreads + tid] = k;
        l = min(l, k);
        h = max(h, k);
        column_stores<J + 1>(w, tid, l, h);
      }
    }
  }

  // The registers' keys and, with kColumn, the LDS column's. The column's loads leave ahead of the
  // registers': issued behind the registers' waits they would be a second round of cold fetches. The
  // registers' loads and waits stay in one block, and a row without a column never sees the column.
  template <bool kColumn>
  SGL_DEVICE void load_resident(uint32_t& l, uint32_t& h) {
    const int tid = static_cast<int>(threadIdx.x);
    float w[kLds];
    if (kColumn) column_loads<0>(w, tid);
    float v[kReg];
#pragma unroll
    for (int j = 0; j < kReg; ++j)
      v[j] = (s + min(j, full - 1) * kThreads)[tid];  // a slot past the row re-reads the last whole one
    const float vp = s[min(full * kThreads + tid, n - 1)];
#pragma unroll
    for (int j = 0; j < kReg; ++j) {
      const uint32_t k = to_key(v[j]);
      key[j] = k;
      l = min(l, k);
      h = max(h, k);
    }
    part = to_key(vp);
    l = min(l, part);
    h = max(h, part);
    if (kColumn) column_stores<0>(w, tid, l, h);
  }

  SGL_DEVICE void load() {
    const int tid = static_cast<int>(threadIdx.x);
    const int last = n - 1;
    full = n / kThreads;
    uint32_t l = 0xFFFFFFFFu, h = 0u;
    if (__builtin_expect(full > kReg, 0)) {
      load_resident<true>(l, h);
    } else {
      load_resident<false>(l, h);
    }
    for (int i = (kReg + kLds) * kThreads + tid; i < n; i += kGroup * kThreads) {
      float w[kGroup];
#pragma unroll
      for (int u = 0; u < kGroup; ++u)
        w[u] = s[min(i + u * kThreads, last)];
#pragma unroll
      for (int u = 0; u < kGroup; ++u) {
        const uint32_t k = to_key(w[u]);
        l = min(l, k);
        h = max(h, k);
      }
    }
    lo = l;
    hi = h;
  }

  // Range and count of this thread's keys, as load() left them (a row has more than kThreads keys).
  SGL_DEVICE void range(uint32_t& l, uint32_t& h, uint32_t& c) const {
    l = lo;
    h = hi;
    c = static_cast<uint32_t>(n - static_cast<int>(threadIdx.x) + kThreads - 1) / kThreads;
  }

  // Whether every key of the row is in registers or the LDS column.
  SGL_DEVICE bool resident() const {
    return n <= (kReg + kLds) * kThreads;
  }

  // The register slots from J on, as f(key, 0, bit of the slot among the registers').
  template <int J, class F>
  SGL_DEVICE void reg_slots(F& f, int full) {
    if constexpr (J < kReg) {
      if (J < full) {
        f(key[J], 0, 1u << J);
        reg_slots<J + 1>(f, full);
      }
    }
  }

  // The keys of a resident row as f(key, group, bit): slot j is bit j of group 0 below kReg and
  // bit j - kReg of group 1 from there on, in for_each's order.
  template <class F>
  SGL_DEVICE void for_each_slot(F&& f) {
    static_assert(kReg <= 32 && kLds <= 32, "a group's slots are the bits of one 32-bit word");
    const int tid = static_cast<int>(threadIdx.x);
    int full = this->full;
    asm volatile("" : "+r"(full));
    reg_slots<0>(f, full);
    const int lds_end = min(full, kReg + kLds);
    for (int j = kReg; j < lds_end; ++j)
      f(spill[(j - kReg) * kThreads + tid], 1, 1u << (j - kReg));
    if (full * kThreads + tid < n) {
      if (full < kReg) {
        f(part, 0, 1u << full);
      } else {
        f(part, 1, 1u << (full - kReg));
      }
    }
  }

  // The register slots from J on. A row's whole slots are a prefix, so the first one it lacks ends the
  // chain: a short row pays nothing for the registers it does not use.
  template <int J, class F>
  SGL_DEVICE void regs(F& f, int tid, int full) {
    if constexpr (J < kReg) {
      if (J < full) {
        f(key[J], J * kThreads + tid);
        regs<J + 1>(f, tid, full);
      }
    }
  }

  template <class F>
  SGL_DEVICE void for_each(F&& f) {
    const int tid = static_cast<int>(threadIdx.x);
    // The slot count is re-read as an opaque scalar per walk: tests on `full` itself are hoisted out of
    // the caller's pass loop as two dozen live masks, most of them spilled and re-read at each slot.
    int full = this->full;
    asm volatile("" : "+r"(full));
    regs<0>(f, tid, full);
    const int lds_end = min(full, kReg + kLds);
    for (int j = kReg; j < lds_end; ++j)
      f(spill[(j - kReg) * kThreads + tid], j * kThreads + tid);
    if (full < kReg + kLds) {
      const int i = full * kThreads + tid;
      if (i < n) f(part, i);
      return;
    }
    // beyond the resident slots: whole slots four loads at a time, then the rest of the row
    const int whole = full * kThreads;
    int i = (kReg + kLds) * kThreads + tid;
    for (; i + 3 * kThreads < whole; i += 4 * kThreads) {
      const float a = s[i], b = s[i + kThreads], c = s[i + 2 * kThreads], d = s[i + 3 * kThreads];
      f(ordered_key(a), i);
      f(ordered_key(b), i + kThreads);
      f(ordered_key(c), i + 2 * kThreads);
      f(ordered_key(d), i + 3 * kThreads);
    }
    for (; i < n; i += kThreads)
      f(ordered_key(s[i]), i);
  }
};

// The gathered scores of one row: kWorld ranks x kTopK.
template <int kWorld>
struct CandidateKeys {
  static constexpr int kPer = kWorld * kTopK / kThreads;
  static_assert(kPer <= 32, "validity is one 32-bit mask per thread");
  uint32_t key[kPer];
  uint32_t valid;

  template <class F>
  SGL_DEVICE void for_each(F&& f) {
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
      if ((valid >> j) & 1u) f(key[j], j);
    }
  }

  // Range and count of this thread's valid keys.
  SGL_DEVICE void range(uint32_t& l, uint32_t& h, uint32_t& c) {
    for_each([&](uint32_t k, int) {
      l = min(l, k);
      h = max(h, k);
      ++c;
    });
  }
};

// Keys of a threshold bin that the search finishes on in LDS instead of walking the row again.
constexpr int kListCap = 2048;
constexpr int kListPer = kListCap / kThreads;

// LDS of the local kernels: the search's scratch, the threshold bin's keys and the rows' column.
template <int kPer>
struct LocalSmem {
  Smem sm;
  uint32_t list[kListCap];
  uint32_t list_len;
  uint32_t out[kTopK];
  uint32_t spill[RowKeys<kPer>::kLds * kThreads];
};

// The top-kTopK of the n > kTopK scores at s: store(e, i, fetch(i)) is called once for every slot
// e < kTopK with the index i of its score (fetch reads what the slot gets, so a thread's reads can
// leave together ahead of its writes). The selected set and its order are those of select_threshold and
// emit_selected over the row (keys above the threshold bin in thread order, then the bin's in thread
// order), reached with less work for a row that is resident:
//   - the digits are searched over the whole row only while the threshold bin holds more than
//     kListCap keys; the bin's keys then go to an LDS list and the remaining digits run on the list;
//   - one walk marks each thread's keys above the bin and in it as bits, so the counts come from the
//     bits and only the winners are visited again, re-read from the row by index.
template <int kPer, class Fetch, class Store>
SGL_DEVICE void select_local(const float* s, int n, LocalSmem<kPer>& lds, Fetch fetch, Store store) {
  using Keys = RowKeys<kPer>;
  const int tid = threadIdx.x;
  const int lane = tid & 63;
  const int wave = tid >> 6;
  Smem& sm = lds.sm;
  Keys keys;
  keys.spill = lds.spill;
  keys.s = s;
  keys.n = n;
  keys.load();
  if (__builtin_expect(!keys.resident(), 0)) {
    // the tail is re-read on every walk: search and emit as the global step does
    uint32_t nvalid;
    const Threshold t = select_threshold(keys, nvalid, sm);
    emit_selected(keys, t, nvalid, sm, [&](uint32_t e, uint32_t, int i) { store(e, i, fetch(i)); }, [](int) {});
    return;
  }
  uint32_t lo = wave_min(keys.lo), hi = wave_max(keys.hi);
  if (lane == 63) {
    sm.wave_min[wave] = lo;
    sm.wave_max[wave] = hi;
  }
  for (int b = tid; b < kBins; b += kThreads)
    sm.hist[0][b] = 0;
  if (tid == 0) lds.list_len = 0;
  lds_barrier();
  // What follows is the same for every thread and came out of LDS, a value per lane to the compiler:
  // taken from one lane (every lane is here), it is scalar code and plain branches.
  const uint32_t kmin = first_lane(waves_min(sm.wave_min));
  const uint32_t range = first_lane(waves_max(sm.wave_max)) - kmin;
  // select_threshold's state: a row of one key value keeps shift 0, prefix 0 (its first kTopK keys win)
  int shift = range == 0 ? 0 : 32 - __clz(range);
  uint32_t prefix = 0, remaining = kTopK, in_bin = static_cast<uint32_t>(n);
  bool done = range == 0;
  int row_passes = 0;
  for (int pass = 0; !done && in_bin > static_cast<uint32_t>(kListCap); ++pass) {
    row_passes = pass + 1;
    const int width = min(kDigitBits, shift);
    const int sh = shift - width;
    uint32_t* hist = sm.hist[pass & 1];
    // the next pass's buffer was last read by the previous pass's pick, which two barriers retired
    for (int b = tid; b < kBins; b += kThreads)
      sm.hist[(pass + 1) & 1][b] = 0;
    if (pass == 0) {
      keys.for_each([&](uint32_t k, int) { atomicAdd(&hist[(k - kmin) >> sh], 1u); });
    } else {
      const uint32_t klo = kmin + (prefix << shift);
      const uint32_t span = 1u << shift;
      keys.for_each([&](uint32_t k, int) {
        const uint32_t d = k - klo;
        if (d < span) atomicAdd(&hist[d >> sh], 1u);
      });
    }
    lds_barrier();
    pick_digit(hist, sm, remaining);
    lds_barrier();
    prefix = (prefix << width) | first_lane(sm.pick[0]);
    remaining -= first_lane(sm.pick[1]);
    in_bin = first_lane(sm.pick[2]);
    shift = sh;
    // the threshold bin holds exactly the keys still needed: take it whole
    done = in_bin == remaining || sh == 0;
  }

  // Bits of this thread's keys above the bin (g) and in it (b), by slot; the last of its keys in
  // the bin stays in a register, which is all of them for most threads.
  // The bin is the keys from k_bin up to k_top (shift < 32; without a key above it k_top saturates).
  const uint32_t k_bin = kmin + (prefix << shift);
  const uint64_t top = ((static_cast<uint64_t>(prefix) + 1u) << shift) - 1u;
  const uint32_t k_top = top >= range ? 0xFFFFFFFFu : kmin + static_cast<uint32_t>(top);
  uint32_t g[2] = {0u, 0u}, b[2] = {0u, 0u};
  uint32_t last = 0;
  keys.for_each_slot([&](uint32_t k, int group, uint32_t bit) {
    const bool over = k > k_top;
    const bool in = k >= k_bin && !over;
    g[group] |= over ? bit : 0u;
    b[group] |= in ? bit : 0u;
    last = in ? k : last;
  });
  last -= kmin;
  uint64_t above = g[0] | (static_cast<uint64_t>(g[1]) << Keys::kReg);
  uint64_t equal = b[0] | (static_cast<uint64_t>(b[1]) << Keys::kReg);
  const auto row_key = [&](int slot) { return Keys::to_key(s[slot * kThreads + tid]) - kmin; };

  if (!done) {
    // The bin's keys, less the bin's base, to the list (in any order: only their values are used).
    const uint32_t low = (1u << shift) - 1u;
    // the counter's address is hidden from the compiler, which would otherwise spread each update
    // over the wave's lanes
    uint32_t zero = 0;
    asm volatile("" : "+v"(zero));
    uint64_t rest = equal;
    if (rest != 0) {
      rest &= ~(1ull << (63 - __builtin_clzll(rest)));
      lds.list[atomicAdd(&lds.list_len + zero, 1u)] = last & low;
    }
    while (__builtin_amdgcn_ballot_w64(rest != 0) != 0) {
      if (rest != 0) {
        const uint32_t u = row_key(__builtin_ctzll(rest));
        rest &= rest - 1u;
        lds.list[atomicAdd(&lds.list_len + zero, 1u)] = u & low;
      }
    }
    lds_barrier();
    // select_threshold's further passes, over the list: its keys are the row's keys under the prefix.
    // The row's last pass left the histogram it did not use zeroed.
    uint32_t c[kListPer];
#pragma unroll
    for (int j = 0; j < kListPer; ++j)
      c[j] = static_cast<uint32_t>(j * kThreads) < in_bin ? lds.list[j * kThreads + tid] : 0u;
    uint32_t sub = 0;  // the digits found here, below the prefix
    for (int pass = 0;; ++pass) {
      const int width = min(kDigitBits, shift);
      const int sh = shift - width;
      const uint32_t mask = (1u << width) - 1u;
      uint32_t* hist = sm.hist[(row_passes + pass) & 1];
      if (pass > 0) {
        for (int e = tid; e < kBins; e += kThreads)
          hist[e] = 0;
        lds_barrier();
      }
#pragma unroll
      for (int j = 0; j < kListPer; ++j) {
        if (static_cast<uint32_t>(j * kThreads) < in_bin) {
          if (static_cast<uint32_t>(j * kThreads + tid) < in_bin && (c[j] >> shift) == sub)
            atomicAdd(&hist[(c[j] >> sh) & mask], 1u);
        }
      }
      lds_barrier();
      pick_digit(hist, sm, remaining);
      lds_barrier();
      sub = (sub << width) | first_lane(sm.pick[0]);
      remaining -= first_lane(sm.pick[1]);
      shift = sh;
      if (first_lane(sm.pick[2]) == remaining || sh == 0) break;
    }
    // This thread's keys of the first bin: above the final bin, in it, or out.
    const auto place = [&](uint32_t u, uint64_t bit) {
      const uint32_t m = (u & low) >> shift;
      if (m > sub) above |= bit;
      if (m == sub) equal |= bit;
    };
    rest = equal;
    equal = 0;
    if (rest != 0) {
      const uint64_t bit = 1ull << (63 - __builtin_clzll(rest));
      rest &= ~bit;
      place(last, bit);
    }
    while (__builtin_amdgcn_ballot_w64(rest != 0) != 0) {
      if (rest != 0) {
        const int slot = __builtin_ctzll(rest);
        rest &= rest - 1u;
        place(row_key(slot), 1ull << slot);
      }
    }
  }

  // emit_selected's slots: the keys above the bin in thread order, then the bin's first `remaining`.
  // (the bin's winners are whatever the keys above it leave of kTopK)
  uint32_t og, oe, total_above, total_equal;
  block_exclusive_scan2(
      static_cast<uint32_t>(__builtin_popcountll(above)),
      static_cast<uint32_t>(__builtin_popcountll(equal)),
      sm,
      &og,
      &oe,
      &total_above,
      &total_equal,
      true);
  static_assert((RowKeys<kPer>::kReg + RowKeys<kPer>::kLds) * kThreads < (1 << kPackedScanBits), "packed scan");
  // Each winner's index goes to its slot in LDS; the slots are then written a thread's two at a
  // time, neighbouring threads to neighbouring addresses.
#pragma unroll
  for (int group = 0; group < 2; ++group) {
    // (a row without the LDS column has no key in the second group)
    uint32_t bits = group == 0 ? static_cast<uint32_t>(above) & ((1u << Keys::kReg) - 1u)
                               : static_cast<uint32_t>(above >> Keys::kReg);
    const int base = group * Keys::kReg * kThreads + tid;
    while (__builtin_amdgcn_ballot_w64(bits != 0) != 0) {
      if (bits != 0) {
        lds.out[og++] = static_cast<uint32_t>(__builtin_ctz(bits) * kThreads + base);
        bits &= bits - 1u;
      }
    }
  }
  oe += total_above;
  while (__builtin_amdgcn_ballot_w64(equal != 0 && oe < static_cast<uint32_t>(kTopK)) != 0) {
    if (equal != 0 && oe < static_cast<uint32_t>(kTopK)) {
      lds.out[oe++] = static_cast<uint32_t>(__builtin_ctzll(equal) * kThreads + tid);
      equal &= equal - 1u;
    }
  }
  lds_barrier();
  int out_i[kTopK / kThreads];
#pragma unroll
  for (int j = 0; j < kTopK / kThreads; ++j)
    out_i[j] = static_cast<int>(lds.out[j * kThreads + tid]);
  decltype(fetch(0)) out_v[kTopK / kThreads];
#pragma unroll
  for (int j = 0; j < kTopK / kThreads; ++j)
    out_v[j] = fetch(out_i[j]);
#pragma unroll
  for (int j = 0; j < kTopK / kThreads; ++j)
    store(j * kThreads + tid, out_i[j], out_v[j]);
}

template <int kPer>
__global__ __launch_bounds__(kThreads) void dcp_local_candidates_kernel(
    const float* __restrict__ logits,
    int64_t stride,
    const int32_t* __restrict__ lengths,
    float* __restrict__ scores,
    int32_t* __restrict__ positions,
    int world,
    int rank) {
  __shared__ LocalSmem<kPer> lds;
  const int64_t row = blockIdx.x;
  float* os = scores + row * kTopK;
  int32_t* op = positions + row * kTopK;
  const float* s = logits + row * stride;
  const int n = lengths[row];
  if (n <= kTopK) {
    for (int e = threadIdx.x; e < kTopK; e += kThreads) {
      const bool in = e < n;
      os[e] = in ? s[e] : __uint_as_float(kNegInfBits);
      op[e] = in ? e * world + rank : -1;
    }
    return;
  }
  select_local<kPer>(
      s,
      n,
      lds,
      [&](int i) { return s[i]; },
      [&](uint32_t e, int i, float v) {
        os[e] = v;
        op[e] = i * world + rank;
      });
}

// Chunks a row of len scores is split into; a row needing fewer than min_chunks stays in one block.
template <int kPer>
SGL_DEVICE int local_chunk_count(int len, int min_chunks, int max_chunks) {
  constexpr int kChunk = kPer * kThreads;
  const int n = (len + kChunk - 1) / kChunk;
  return n < min_chunks ? 1 : min(n, max_chunks);
}

// Chunked local step for long rows: block (row, c) takes the top-2048 of chunk c (kPer * kThreads
// scores; the last chunk takes the rest of the row). A row of one chunk writes its result directly;
// longer rows write per-chunk candidates for the merge kernel. The top-k of the union of the chunks'
// top-k sets is the row's top-k, so the result is exact.
template <int kPer>
__global__ __launch_bounds__(kThreads) void dcp_local_chunk_kernel(
    const float* __restrict__ logits,
    int64_t stride,
    const int32_t* __restrict__ lengths,
    float* __restrict__ scores,
    int32_t* __restrict__ positions,
    float* __restrict__ chunk_scores,
    int32_t* __restrict__ chunk_positions,
    int min_chunks,
    int max_chunks,
    int world,
    int rank) {
  constexpr int kChunk = kPer * kThreads;
  __shared__ LocalSmem<kPer> lds;
  const int64_t row = blockIdx.x;
  const int c = static_cast<int>(blockIdx.y);
  const int len = lengths[row];
  const int nch = local_chunk_count<kPer>(len, min_chunks, max_chunks);
  if (c >= nch) return;
  const int begin = c * kChunk;
  const int end = c == nch - 1 ? len : begin + kChunk;
  float* os;
  int32_t* op;
  if (nch == 1) {
    os = scores + row * kTopK;
    op = positions + row * kTopK;
  } else {
    os = chunk_scores + (row * max_chunks + c) * kTopK;
    op = chunk_positions + (row * max_chunks + c) * kTopK;
  }
  const float* s = logits + row * stride + begin;
  const int n = max(end - begin, 0);
  if (n <= kTopK) {
    for (int e = threadIdx.x; e < kTopK; e += kThreads) {
      const bool in = e < n;
      os[e] = in ? s[e] : __uint_as_float(kNegInfBits);
      op[e] = in ? (begin + e) * world + rank : -1;
    }
    return;
  }
  select_local<kPer>(
      s,
      n,
      lds,
      [&](int i) { return s[i]; },
      [&](uint32_t e, int i, float v) {
        os[e] = v;
        op[e] = (begin + i) * world + rank;
      });
}

// Merge for rows of more than one chunk: the top-2048 of the chunks' candidates (nch * 2048 scores,
// contiguous per row), carrying each winner's global position.
template <int kPer>
__global__ __launch_bounds__(kThreads) void dcp_local_merge_kernel(
    const int32_t* __restrict__ lengths,
    const float* __restrict__ chunk_scores,
    const int32_t* __restrict__ chunk_positions,
    float* __restrict__ scores,
    int32_t* __restrict__ positions,
    int min_chunks,
    int max_chunks) {
  __shared__ LocalSmem<kPer> lds;
  const int64_t row = blockIdx.x;
  const int len = lengths[row];
  const int nch = local_chunk_count<kPer>(len, min_chunks, max_chunks);
  if (nch == 1) return;
  const int64_t base = row * max_chunks * kTopK;
  float* os = scores + row * kTopK;
  int32_t* op = positions + row * kTopK;
  const float* s = chunk_scores + base;
  struct Candidate {
    float score;
    int32_t position;
  };
  select_local<kPer>(
      s,
      nch * kTopK,
      lds,
      [&](int i) { return Candidate{s[i], chunk_positions[base + i]}; },
      [&](uint32_t e, int, Candidate c) {
        os[e] = c.score;
        op[e] = c.position;
      });
}

// dsa_dcp_sharded._localize_compact_kernel on the block's kTopK LDS slots: this rank's rows
// (slot % kWorld == rank, as slot // kWorld) first in slot order, -1 after, and their count.
template <int kWorld>
SGL_DEVICE void
localize_compact(const int32_t* slots, int rank, Smem& sm, int32_t* local_row, int32_t* lens, int64_t row) {
  static_assert(kTopK == 2 * kThreads, "two slots a thread");
  const int e0 = 2 * static_cast<int>(threadIdx.x);
  const int32_t x0 = slots[e0], x1 = slots[e0 + 1];
  const uint32_t own0 = (x0 >= 0 && x0 % kWorld == rank) ? 1u : 0u;
  const uint32_t own1 = (x1 >= 0 && x1 % kWorld == rank) ? 1u : 0u;
  uint32_t before, unused_b, n, unused_t;
  block_exclusive_scan2(own0 + own1, 0u, sm, &before, &unused_b, &n, &unused_t);
  const uint32_t d0 = own0 ? before : n + e0 - before;
  const uint32_t b1 = before + own0;
  const uint32_t d1 = own1 ? b1 : n + (e0 + 1) - b1;
  local_row[d0] = own0 ? x0 / kWorld : -1;
  local_row[d1] = own1 ? x1 / kWorld : -1;
  if (threadIdx.x == 0) lens[row] = static_cast<int32_t>(n);
}

template <int kWorld, bool kLocalize>
__global__ __launch_bounds__(kThreads) void dcp_global_slots_kernel(
    const float* __restrict__ gathered,
    const int32_t* __restrict__ positions,
    int rows,
    int rank,
    const int32_t* __restrict__ global_lens,
    const int32_t* __restrict__ page_table,
    int64_t page_table_stride,
    int span,
    int32_t* __restrict__ out,
    int32_t* __restrict__ local_lens) {
  using Keys = CandidateKeys<kWorld>;
  __shared__ Smem sm;
  __shared__ int32_t slots[kLocalize ? kTopK : 1];
  const int tid = threadIdx.x;
  const int row = blockIdx.x;
  const int len = global_lens[row];
  Keys keys;
  keys.valid = 0;
#pragma unroll
  for (int j = 0; j < Keys::kPer; ++j) {
    const int c = j * kThreads + tid;
    const int r = c / kTopK;
    const int e = c % kTopK;
    // a rank holds positions r, r + world, ...; gathers leave entries past its count undefined
    const int n = min((len + kWorld - 1 - r) / kWorld, kTopK);
    keys.key[j] = 0;
    if (e < n) {
      keys.key[j] = ordered_key(gathered[(static_cast<int64_t>(r) * rows + row) * kTopK + e]);
      keys.valid |= 1u << j;
    }
  }
  uint32_t nvalid;
  const Threshold t = select_threshold(keys, nvalid, sm);
  const int32_t* pt = page_table + static_cast<int64_t>(row) * page_table_stride;
  const int32_t* pos = positions + static_cast<int64_t>(row) * kTopK;
  int32_t* o = out + static_cast<int64_t>(row) * kTopK;
  emit_selected(
      keys,
      t,
      nvalid,
      sm,
      [&](uint32_t e, uint32_t, int j) {
        const int c = j * kThreads + tid;
        int32_t slot = -1;
        if (c / kTopK == rank) {
          const int p = pos[c % kTopK];
          slot = pt[p / span] * span + p % span;
        }
        if constexpr (kLocalize) {
          slots[e] = slot;
        } else {
          o[e] = slot;
        }
      },
      [&](int e) {
        if constexpr (kLocalize) {
          slots[e] = -1;
        } else {
          o[e] = -1;
        }
      });
  if constexpr (kLocalize) {
    // the uncompacted slots never leave LDS; out gets only this rank's compacted rows
    lds_barrier();
    localize_compact<kWorld>(slots, rank, sm, o, local_lens, row);
  }
}

}  // namespace dcp_topk_hip_detail

template <int kPer>
struct DcpLocalCandidatesHip {
  static void
  run(const tvm::ffi::TensorView logits,
      const tvm::ffi::TensorView lengths,
      const tvm::ffi::TensorView scores,
      const tvm::ffi::TensorView positions,
      const int64_t world,
      const int64_t rank) {
    using namespace host;
    using namespace dcp_topk_hip_detail;
    const int64_t rows = lengths.size(0);
    RuntimeCheck(logits.stride(1) == 1, "logits rows must be contiguous");
    RuntimeCheck(logits.size(0) >= rows, "one logits row per length");
    RuntimeCheck(
        scores.size(0) == rows && scores.size(1) == kTopK && scores.is_contiguous(),
        "scores must be a dense [rows, 2048]");
    RuntimeCheck(
        positions.size(0) == rows && positions.size(1) == kTopK && positions.is_contiguous(),
        "positions must be a dense [rows, 2048]");
    if (rows == 0) return;
    LaunchKernel(static_cast<uint32_t>(rows), kThreads, logits.device())(
        dcp_local_candidates_kernel<kPer>,
        static_cast<const float*>(logits.data_ptr()),
        logits.stride(0),
        static_cast<const int32_t*>(lengths.data_ptr()),
        static_cast<float*>(scores.data_ptr()),
        static_cast<int32_t*>(positions.data_ptr()),
        static_cast<int>(world),
        static_cast<int>(rank));
  }
};

template <int kPer>
struct DcpLocalCandidatesChunkedHip {
  static void
  run(const tvm::ffi::TensorView logits,
      const tvm::ffi::TensorView lengths,
      const tvm::ffi::TensorView scores,
      const tvm::ffi::TensorView positions,
      const tvm::ffi::TensorView chunk_scores,
      const tvm::ffi::TensorView chunk_positions,
      const int64_t min_chunks,
      const int64_t world,
      const int64_t rank) {
    using namespace host;
    using namespace dcp_topk_hip_detail;
    const int64_t rows = lengths.size(0);
    const int64_t max_chunks = chunk_scores.size(1);
    RuntimeCheck(logits.stride(1) == 1, "logits rows must be contiguous");
    RuntimeCheck(logits.size(0) >= rows, "one logits row per length");
    RuntimeCheck(
        scores.size(0) == rows && scores.size(1) == kTopK && scores.is_contiguous(),
        "scores must be a dense [rows, 2048]");
    RuntimeCheck(
        positions.size(0) == rows && positions.size(1) == kTopK && positions.is_contiguous(),
        "positions must be a dense [rows, 2048]");
    RuntimeCheck(
        chunk_scores.size(0) == rows && chunk_scores.size(2) == kTopK && chunk_scores.is_contiguous(),
        "chunk_scores must be a dense [rows, max_chunks, 2048]");
    RuntimeCheck(
        chunk_positions.size(0) == rows && chunk_positions.size(1) == max_chunks && chunk_positions.size(2) == kTopK &&
            chunk_positions.is_contiguous(),
        "chunk_positions must be a dense [rows, max_chunks, 2048]");
    // the merge holds every candidate of a row in registers
    RuntimeCheck(max_chunks >= 1 && max_chunks * kTopK <= kPer * kThreads, "max_chunks out of range");
    RuntimeCheck(min_chunks >= 1, "min_chunks must be positive");
    if (rows == 0) return;
    LaunchKernel(dim3(static_cast<uint32_t>(rows), static_cast<uint32_t>(max_chunks)), kThreads, logits.device())(
        dcp_local_chunk_kernel<kPer>,
        static_cast<const float*>(logits.data_ptr()),
        logits.stride(0),
        static_cast<const int32_t*>(lengths.data_ptr()),
        static_cast<float*>(scores.data_ptr()),
        static_cast<int32_t*>(positions.data_ptr()),
        static_cast<float*>(chunk_scores.data_ptr()),
        static_cast<int32_t*>(chunk_positions.data_ptr()),
        static_cast<int>(min_chunks),
        static_cast<int>(max_chunks),
        static_cast<int>(world),
        static_cast<int>(rank));
    if (max_chunks == 1) return;
    LaunchKernel(static_cast<uint32_t>(rows), kThreads, logits.device())(
        dcp_local_merge_kernel<kPer>,
        static_cast<const int32_t*>(lengths.data_ptr()),
        static_cast<const float*>(chunk_scores.data_ptr()),
        static_cast<const int32_t*>(chunk_positions.data_ptr()),
        static_cast<float*>(scores.data_ptr()),
        static_cast<int32_t*>(positions.data_ptr()),
        static_cast<int>(min_chunks),
        static_cast<int>(max_chunks));
  }
};

template <int kWorld>
struct DcpGlobalSlotsHip {
  static void
  run(const tvm::ffi::TensorView gathered,
      const tvm::ffi::TensorView positions,
      const tvm::ffi::TensorView global_lens,
      const tvm::ffi::TensorView page_table,
      const tvm::ffi::TensorView out,
      const int64_t span,
      const int64_t rank) {
    using namespace host;
    using namespace dcp_topk_hip_detail;
    const int64_t rows = out.size(0);
    RuntimeCheck(
        gathered.size(0) == kWorld * rows && gathered.size(1) == kTopK && gathered.is_contiguous(),
        "gathered must be a dense rank-major [world * rows, 2048]");
    RuntimeCheck(
        positions.size(0) == rows && positions.size(1) == kTopK && positions.is_contiguous(),
        "positions must be this rank's dense [rows, 2048]");
    RuntimeCheck(rank >= 0 && rank < kWorld, "rank out of range");
    RuntimeCheck(global_lens.size(0) >= rows, "one length per row");
    RuntimeCheck(page_table.stride(1) == 1 && page_table.size(0) >= rows, "page table rows must be contiguous");
    RuntimeCheck(out.size(1) == kTopK && out.is_contiguous(), "out must be a dense [rows, 2048]");
    if (rows == 0) return;
    LaunchKernel(static_cast<uint32_t>(rows), kThreads, out.device())(
        dcp_global_slots_kernel<kWorld, false>,
        static_cast<const float*>(gathered.data_ptr()),
        static_cast<const int32_t*>(positions.data_ptr()),
        static_cast<int>(rows),
        static_cast<int>(rank),
        static_cast<const int32_t*>(global_lens.data_ptr()),
        static_cast<const int32_t*>(page_table.data_ptr()),
        page_table.stride(0),
        static_cast<int>(span),
        static_cast<int32_t*>(out.data_ptr()),
        static_cast<int32_t*>(nullptr));
  }
};

template <int kWorld>
struct DcpGlobalSlotsLocalizedHip {
  // DcpGlobalSlotsHip's slots, compacted as dsa_dcp_sharded.dcp_localize_compact does, in one
  // launch: out gets this rank's local rows (slot // world), -1 after.
  static void
  run(const tvm::ffi::TensorView gathered,
      const tvm::ffi::TensorView positions,
      const tvm::ffi::TensorView global_lens,
      const tvm::ffi::TensorView page_table,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView local_lens,
      const int64_t span,
      const int64_t rank) {
    using namespace host;
    using namespace dcp_topk_hip_detail;
    const int64_t rows = out.size(0);
    RuntimeCheck(
        gathered.size(0) == kWorld * rows && gathered.size(1) == kTopK && gathered.is_contiguous(),
        "gathered must be a dense rank-major [world * rows, 2048]");
    RuntimeCheck(
        positions.size(0) == rows && positions.size(1) == kTopK && positions.is_contiguous(),
        "positions must be this rank's dense [rows, 2048]");
    RuntimeCheck(rank >= 0 && rank < kWorld, "rank out of range");
    RuntimeCheck(global_lens.size(0) >= rows, "one length per row");
    RuntimeCheck(page_table.stride(1) == 1 && page_table.size(0) >= rows, "page table rows must be contiguous");
    RuntimeCheck(out.size(1) == kTopK && out.is_contiguous(), "out must be a dense [rows, 2048]");
    RuntimeCheck(local_lens.size(0) >= rows && local_lens.is_contiguous(), "one local length per row");
    if (rows == 0) return;
    LaunchKernel(static_cast<uint32_t>(rows), kThreads, out.device())(
        dcp_global_slots_kernel<kWorld, true>,
        static_cast<const float*>(gathered.data_ptr()),
        static_cast<const int32_t*>(positions.data_ptr()),
        static_cast<int>(rows),
        static_cast<int>(rank),
        static_cast<const int32_t*>(global_lens.data_ptr()),
        static_cast<const int32_t*>(page_table.data_ptr()),
        page_table.stride(0),
        static_cast<int>(span),
        static_cast<int32_t*>(out.data_ptr()),
        static_cast<int32_t*>(local_lens.data_ptr()));
  }
};

}  // namespace sglang
