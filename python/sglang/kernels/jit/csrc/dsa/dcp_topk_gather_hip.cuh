// DCP8 sparse-attention top-2048 on AMD: exchange, global select and local compaction in one launch.
//
// After dcp_topk_hip.cuh's local step, one 1024-thread block per query row publishes the rank's
// 2048 candidate scores in IPC memory, crosses one barrier with the 7 peers, selects the global
// top-2048 as dcp_global_slots_kernel does, and writes the rank's own winners as local KV slots
// compacted to the front (-1 after) with their count. It replaces the all-gather,
// dcp_global_slots_kernel and the localize-compact launch.
//
// Cut-ahead: next to the full row, a rank publishes the keys of its candidates above a cut edge
// (at least kCutTarget, at most kCutCap of them) and a header {count, edge, min key, max key}.
// Every rank selects over the same published keys with the full set's min and count, so the ranks
// agree on every check below. Whenever every withheld key lies below the threshold's floor, it
// changes no choice of the radix descent and the threshold is the full set's; if the ties at it
// are also taken whole, the result is the full set's. Otherwise the row pulls the full rows, and
// reuses the threshold when only the ties failed.
// DCP interleaves positions over the ranks, so the ranks' candidate scores are alike and a rank
// wins about 2048 / 8 of them: the cut-ahead path is the common one.
//
// Row i only releases and waits on row i of its peers. Each row has its own epoch because
// consecutive launches can have different row counts. The epoch parity selects one of two
// IPC halves so a rank one launch ahead cannot overwrite data still in use.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <hip/hip_runtime.h>
#include <tvm/ffi/container/tensor.h>

#include "dcp_topk_hip.cuh"
#include <cstdint>
#include <cstdlib>
#include <custom_all_reduce.cuh>

namespace sglang {

namespace dcp_topk_gather_hip_detail {

using namespace dcp_topk_hip_detail;

inline constexpr int kWorld = 8;
inline constexpr int kMaxRows = 384;
inline constexpr int kPerRank = kTopK / kThreads;
// Measured margin, not a bound: a rank wins about 256 of its candidates, so a cut at 384 or more
// keys leaves the withheld ones well below the threshold bin.
inline constexpr int kCutTarget = 384;
inline constexpr int kCutCap = 512;
inline constexpr int kHeaderWords = 4;
// dcp_a2a_hip.py's _TOPK_ROW_WORDS: [kTopK fp32 scores][kCutCap uint32 keys][header] per row
inline constexpr int kRowWords = kTopK + kCutCap + kHeaderWords;
inline constexpr int64_t kHalfWords = int64_t{kMaxRows} * kRowWords;
// dcp_a2a_hip.cuh's flags are the first 64 blocks x 8 ranks words of the tail
inline constexpr int kFlagBase = 64 * kWorld;
// 100 MHz gfx950 wall clock: a peer that never arrives traps after 60 s instead of hanging
inline constexpr uint64_t kWaitTimeoutTicks = 6000000000ULL;

inline constexpr int kPeerThreads = kThreads / kWorld;
static_assert(kPeerThreads * 4 == kCutCap && kRowWords % 4 == 0);
// block_exclusive_scan3 packs per-block counts of the kWorld * kTopK full-row keys in 16 bits
static_assert(kWorld * kTopK < (1 << 16));

// select_cut's outcome; the same on every rank of the group.
enum class CutResult { kDone, kFullKnownThreshold, kFull };

struct CutOutcome {
  CutResult result;
  Threshold t;  // the full set's threshold when kFullKnownThreshold
};

// header words
inline constexpr int kHdrCount = 0;  // keys published ahead of the cut; > kCutCap: none
inline constexpr int kHdrEdge = 1;   // every withheld key is below it; 0 when none is withheld
inline constexpr int kHdrMin = 2;    // the rank's smallest candidate key (0xFFFFFFFF if none)
inline constexpr int kHdrMax = 3;

struct Params {
  const float* __restrict__ scores;       // [rows, kTopK] this rank's local candidates
  const int32_t* __restrict__ positions;  // [rows, kTopK] their global positions
  const int32_t* __restrict__ global_lens;
  const int32_t* __restrict__ page_table;
  int64_t page_table_stride;
  int32_t* __restrict__ out;      // [rows, kTopK]
  int32_t* __restrict__ out_len;  // [rows]
  uint32_t* data[kWorld];         // cached IPC: [2 halves][kMaxRows][kRowWords]
  uint32_t* flags[kWorld];        // uncached IPC: [kMaxRows][kWorld] flags after the a2a flags
  // Rank-local: kMaxRows row epochs followed by the cumulative full-row pull count.
  int32_t* __restrict__ state;
  int32_t rows;
  int32_t rank;
  int32_t span;
};

SGL_DEVICE uint32_t next_flag(int32_t epoch) {
  const uint32_t f = static_cast<uint32_t>(epoch) + 1u;
  return f == 0u ? 2u : f;
}

// Valid candidates rank r holds for a row of len positions (r, r + world, ...).
SGL_DEVICE int rank_count(int len, int r) {
  return min((len + kWorld - 1 - r) / kWorld, kTopK);
}

// Exclusive scans of three counts in thread order, 16 bits each (a block holds at most 32768
// keys), with the first two counts' totals.
SGL_DEVICE void block_exclusive_scan3(
    uint32_t a,
    uint32_t b,
    uint32_t c,
    Smem& sm,
    uint32_t* oa,
    uint32_t* ob,
    uint32_t* oc,
    uint32_t* ta,
    uint32_t* tb) {
  const int lane = threadIdx.x & 63;
  const int wave = threadIdx.x >> 6;
  const uint64_t v = a | (static_cast<uint64_t>(b) << 16) | (static_cast<uint64_t>(c) << 32);
  uint64_t x = v;
#pragma unroll
  for (int o = 1; o < 64; o <<= 1) {
    const uint64_t y = __shfl_up(x, o);
    if (lane >= o) x += y;
  }
  if (lane == 63) {
    sm.wave_sum[wave] = static_cast<uint32_t>(x);
    sm.wave_sum_b[wave] = static_cast<uint32_t>(x >> 32);
  }
  lds_barrier();
  uint64_t base = 0, total = 0;
#pragma unroll
  for (int w = 0; w < kWaves; ++w) {
    const uint64_t s = sm.wave_sum[w] | (static_cast<uint64_t>(sm.wave_sum_b[w]) << 32);
    base += w < wave ? s : 0u;
    total += s;
  }
  const uint64_t ex = base + x - v;
  *oa = static_cast<uint32_t>(ex) & 0xFFFFu;
  *ob = static_cast<uint32_t>(ex >> 16) & 0xFFFFu;
  *oc = static_cast<uint32_t>(ex >> 32) & 0xFFFFu;
  *ta = static_cast<uint32_t>(total) & 0xFFFFu;
  *tb = static_cast<uint32_t>(total >> 16) & 0xFFFFu;
}

// This rank's candidates of the row: thread t holds e = t and e = t + kThreads.
struct OwnKeys {
  uint32_t key[kPerRank];
  uint32_t valid;

  template <class F>
  SGL_DEVICE void for_each(F&& f) {
#pragma unroll
    for (int j = 0; j < kPerRank; ++j) {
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

// Each pair of waves owns four adjacent keys per lane from one peer.
struct CutKeys {
  static constexpr int kPer = kPerRank + 4;
  uint32_t key[kPer];
  uint32_t valid;

  template <class F>
  SGL_DEVICE void for_each(F&& f) {
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
      if ((valid >> j) & 1u) f(key[j], j);
    }
  }
};

// Publishes the row's full scores, its keys ahead of the cut and the header in this rank's half.
SGL_DEVICE void
publish_row(const Params& p, const OwnKeys& own_keys, int n_own, const float* own, uint32_t* pub, Smem& sm) {
  const int tid = threadIdx.x;
#pragma unroll
  for (int i = 0; i < kPerRank; ++i)
    pub[i * kThreads + tid] = __float_as_uint(own[i * kThreads + tid]);

  OwnKeys keys = own_keys;
  const KeyRange r = reduce_key_range(keys, sm);
  uint32_t count = static_cast<uint32_t>(n_own);
  uint32_t edge = 0;
  const uint32_t range = r.hi - r.lo;
  if (n_own > kCutTarget && range != 0) {
    // radix passes over the own keys until the highest bins holding at least kCutTarget of them
    // hold at most kCutCap: a coarse bin at the cut can hold more than kCutCap - kCutTarget
    int shift = 32 - __clz(range);
    uint32_t prefix = 0, need = kCutTarget, kept = 0;
    for (int pass = 0; shift > 0; ++pass) {
      const int width = min(kDigitBits, shift);
      const int s = shift - width;
      const uint32_t mask = (1u << width) - 1u;
      uint32_t* hist = sm.hist[pass & 1];
      for (int b = tid; b < kBins; b += kThreads)
        sm.hist[(pass + 1) & 1][b] = 0;
      keys.for_each([&](uint32_t k, int) {
        const uint32_t u = k - r.lo;
        if (high_bits(u, shift) == prefix) atomicAdd(&hist[(u >> s) & mask], 1u);
      });
      lds_barrier();
      pick_digit(hist, sm, need);
      lds_barrier();
      prefix = (prefix << width) | sm.pick[0];
      shift = s;
      count = kept + sm.pick[1] + sm.pick[2];
      if (count <= kCutCap) break;
      kept += sm.pick[1];
      need -= sm.pick[1];
    }
    edge = r.lo + (prefix << shift);
  } else if (n_own > kCutTarget) {
    count = kCutCap + 1;  // all keys equal: no cut separates them
  }
  if (count == static_cast<uint32_t>(n_own)) edge = 0;

  if (count <= kCutCap) {
    uint32_t ahead = 0;
    keys.for_each([&](uint32_t k, int) { ahead += k >= edge; });
    uint32_t at;
    block_inclusive_scan(ahead, sm, &at);
    uint32_t* cut = pub + kTopK;
    keys.for_each([&](uint32_t k, int) {
      if (k >= edge) cut[at++] = k;
    });
  }
  if (tid == 0) {
    uint32_t* hdr = pub + kTopK + kCutCap;
    hdr[kHdrCount] = count;
    hdr[kHdrEdge] = edge;
    hdr[kHdrMin] = r.lo;
    hdr[kHdrMax] = r.hi;
  }
}

// A matching row on every peer must publish before this block pulls its keys.
SGL_DEVICE void exchange_barrier(const Params& p, int row, uint32_t flag) {
  const int tid = threadIdx.x;
  // The signaling wave must not release before the other waves finish their stores.
  __syncthreads();
  if (tid < kWorld && tid != p.rank) {
    const int base = kFlagBase + row * kWorld;
    __hip_atomic_store(&p.flags[tid][base + p.rank], flag, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    const uint32_t* fp = &p.flags[p.rank][base + tid];
    const uint64_t t0 = __builtin_amdgcn_s_memrealtime();
    while (static_cast<int32_t>(__hip_atomic_load(fp, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - flag) < 0) {
      if ((__builtin_amdgcn_s_memrealtime() - t0) > kWaitTimeoutTicks) __builtin_trap();
    }
  }
  __syncthreads();
}

// Writes the own winners of threshold t: keys above it in thread order, then those at it, of
// which the first t.remaining over every rank's keys in thread order are taken. Returns false,
// writing nothing, when `whole_ties` is set and the keys at the threshold are not all taken.
template <class Keys, class Mine, class OwnE>
SGL_DEVICE bool
emit_own(const Params& p, int row, Keys& keys, const Threshold& t, Smem& sm, bool whole_ties, Mine mine, OwnE own_e) {
  const int tid = threadIdx.x;
  uint32_t equal = 0, own_greater = 0, own_equal = 0;
  keys.for_each([&](uint32_t k, int j) {
    const uint32_t m = high_bits(k - t.kmin, t.shift);
    equal += m == t.prefix;
    own_greater += mine(j) && m > t.prefix;
    own_equal += mine(j) && m == t.prefix;
  });
  uint32_t oe, og, oo, total_equal, total_own_greater;
  block_exclusive_scan3(equal, own_greater, own_equal, sm, &oe, &og, &oo, &total_equal, &total_own_greater);
  if (whole_ties && total_equal != t.remaining) return false;

  const int32_t* pt = p.page_table + static_cast<int64_t>(row) * p.page_table_stride;
  const int32_t* pos = p.positions + static_cast<int64_t>(row) * kTopK;
  int32_t* o = p.out + static_cast<int64_t>(row) * kTopK;
  const auto local_slot = [&](int j) {
    const int g = pos[own_e(j)];
    return (pt[g / p.span] * p.span + g % p.span) / kWorld;
  };
  uint32_t taken = 0;
  keys.for_each([&](uint32_t k, int j) {
    const uint32_t m = high_bits(k - t.kmin, t.shift);
    if (m > t.prefix) {
      if (mine(j)) o[og++] = local_slot(j);
    } else if (m == t.prefix) {
      if (mine(j)) {
        if (oe < t.remaining) {
          o[total_own_greater + oo] = local_slot(j);
          ++taken;
        }
        ++oo;
      }
      ++oe;
    }
  });
  taken = wave_sum(taken);
  if ((tid & 63) == 63) sm.wave_min[tid >> 6] = taken;  // wave_sum is valid in lane 63 only
  lds_barrier();
  int count = static_cast<int>(total_own_greater);
#pragma unroll
  for (int w = 0; w < kWaves; ++w)
    count += static_cast<int>(sm.wave_min[w]);
  for (int e = count + tid; e < kTopK; e += kThreads)
    o[e] = -1;
  if (tid == 0) p.out_len[row] = count;
  return true;
}

// Global selection over every rank's keys ahead of its cut. Unless kDone, the row must pull the
// full rows.
SGL_DEVICE CutOutcome select_cut(const Params& p, int row, int64_t off, int len, const OwnKeys& own_keys, Smem& sm) {
  __shared__ uint32_t hdr[kWorld][kHeaderWords];
  const int tid = threadIdx.x;
  CutKeys keys;
#pragma unroll
  for (int j = 0; j < kPerRank; ++j)
    keys.key[j] = own_keys.key[j];
  const int peer = tid / kPeerThreads;
  const int start = (tid % kPeerThreads) * 4;
  if (peer != p.rank) {
    const uint4 v = *reinterpret_cast<const uint4*>(p.data[peer] + off + kTopK + start);
    keys.key[kPerRank] = v.x;
    keys.key[kPerRank + 1] = v.y;
    keys.key[kPerRank + 2] = v.z;
    keys.key[kPerRank + 3] = v.w;
  }
  if (tid < kWorld * kHeaderWords) {
    const int r = tid / kHeaderWords;
    hdr[r][tid % kHeaderWords] = p.data[r][off + kTopK + kCutCap + tid % kHeaderWords];
  }
  __syncthreads();

  KeyRange full{0xFFFFFFFFu, 0, 0};
  uint32_t published = 0;
  bool cut_ok = true;
#pragma unroll
  for (int r = 0; r < kWorld; ++r) {
    const int n = rank_count(len, r);
    const uint32_t count = hdr[r][kHdrCount];
    full.cnt += n;
    if (n > 0) full.lo = min(full.lo, hdr[r][kHdrMin]);
    full.hi = max(full.hi, hdr[r][kHdrMax]);
    cut_ok &= count <= kCutCap;
    published += min(count, static_cast<uint32_t>(n));
  }
  if (!cut_ok || published < min(full.cnt, static_cast<uint32_t>(kTopK))) return {CutResult::kFull, {}};
  // own keys as published: those at or above the own edge (0 when none is withheld)
  const uint32_t own_edge = hdr[p.rank][kHdrEdge];
  keys.valid = 0;
#pragma unroll
  for (int j = 0; j < kPerRank; ++j)
    if (((own_keys.valid >> j) & 1u) && own_keys.key[j] >= own_edge) keys.valid |= 1u << j;
  if (peer != p.rank) {
    const uint32_t count = hdr[peer][kHdrCount];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (start + j < count) keys.valid |= 1u << (kPerRank + j);
  }

  for (int b = tid; b < kBins; b += kThreads)
    sm.hist[0][b] = 0;
  lds_barrier();
  const Threshold t = descend_threshold(keys, full, sm);
  const uint32_t t_floor = threshold_floor(t);
#pragma unroll
  for (int r = 0; r < kWorld; ++r) {
    const uint32_t edge = hdr[r][kHdrEdge];
    if (edge != 0 && edge > t_floor) return {CutResult::kFull, {}};
  }
  const bool done = emit_own(
      p,
      row,
      keys,
      t,
      sm,
      /*whole_ties=*/true,
      [](int j) { return j < kPerRank; },
      [&](int j) { return j * kThreads + tid; });
  return {done ? CutResult::kDone : CutResult::kFullKnownThreshold, t};
}

// Global selection over every rank's full row, in dcp_global_slots_kernel's key layout. With kKnown,
// `known` is the full set's threshold, which then is not searched again.
template <bool kKnown>
SGL_DEVICE void
select_full(const Params& p, int row, int64_t off, int len, const float* own, Smem& sm, const Threshold& known) {
  using Keys = CandidateKeys<kWorld>;
  static_assert(Keys::kPer == kWorld * kPerRank, "a thread holds kPerRank scores of every rank");
  const int tid = threadIdx.x;
  // all pulls are issued before any is used, so the 7 links overlap in one round trip
  uint32_t raw[Keys::kPer];
#pragma unroll
  for (int j = 0; j < Keys::kPer; ++j) {
    const int r = j / kPerRank;
    const int e = (j % kPerRank) * kThreads + tid;
    raw[j] = r == p.rank ? __float_as_uint(own[e]) : p.data[r][off + e];
  }
  Keys keys;
  keys.valid = 0;
#pragma unroll
  for (int j = 0; j < Keys::kPer; ++j) {
    const int r = j / kPerRank;
    const int e = (j % kPerRank) * kThreads + tid;
    keys.key[j] = 0;
    // entries past a rank's count are undefined
    if (e < rank_count(len, r)) {
      keys.key[j] = ordered_key(__uint_as_float(raw[j]));
      keys.valid |= 1u << j;
    }
  }
  Threshold t = known;
  if constexpr (!kKnown) {
    uint32_t nvalid;
    t = select_threshold(keys, nvalid, sm);
  }
  emit_own(
      p,
      row,
      keys,
      t,
      sm,
      /*whole_ties=*/false,
      [&](int j) { return j / kPerRank == p.rank; },
      [&](int j) { return (j % kPerRank) * kThreads + tid; });
}

__global__ __launch_bounds__(kThreads) void dcp_topk_gather_kernel(const Params p) {
  __shared__ Smem sm;
  const int tid = threadIdx.x;
  for (int row = static_cast<int>(blockIdx.x); row < p.rows; row += static_cast<int>(gridDim.x)) {
    const uint32_t flag = next_flag(p.state[row]);
    const int64_t off = static_cast<int64_t>(flag & 1u) * kHalfWords + static_cast<int64_t>(row) * kRowWords;
    const float* own = p.scores + static_cast<int64_t>(row) * kTopK;
    const int len = p.global_lens[row];
    const int n_own = rank_count(len, p.rank);

    OwnKeys own_keys;
    own_keys.valid = 0;
#pragma unroll
    for (int i = 0; i < kPerRank; ++i) {
      const int e = i * kThreads + tid;
      own_keys.key[i] = 0;
      if (e < n_own) {
        own_keys.key[i] = ordered_key(own[e]);
        own_keys.valid |= 1u << i;
      }
    }
    publish_row(p, own_keys, n_own, own, p.data[p.rank] + off, sm);
    exchange_barrier(p, row, flag);

    const CutOutcome cut = select_cut(p, row, off, len, own_keys, sm);
    if (cut.result != CutResult::kDone) {
      if (tid == 0) atomicAdd(&p.state[kMaxRows], 1);
      lds_barrier();
      if (cut.result == CutResult::kFullKnownThreshold) {
        select_full<true>(p, row, off, len, own, sm, cut.t);
      } else {
        select_full<false>(p, row, off, len, own, sm, cut.t);
      }
    }
    if (tid == 0) p.state[row] = static_cast<int32_t>(flag);
    if (row + static_cast<int>(gridDim.x) < p.rows) __syncthreads();
  }
}

}  // namespace dcp_topk_gather_hip_detail

struct DcpTopkGatherHip {
  static uint32_t resolve_grid(const int64_t n_rows, const DLDevice dev) {
    using namespace dcp_topk_gather_hip_detail;
    static int cu_count[64] = {};
    static int max_occ[64] = {};
    CHECK_HOST(dev.device_id >= 0 && dev.device_id < 64) << "device id " << dev.device_id;
    int& cus = cu_count[dev.device_id];
    int& occ = max_occ[dev.device_id];
    if (cus == 0) {
      CHECK_HOST(hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, dev.device_id) == hipSuccess)
          << "hipDeviceGetAttribute failed";
      CHECK_HOST(hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ, dcp_topk_gather_kernel, kThreads, 0) == hipSuccess)
          << "hipOccupancyMaxActiveBlocksPerMultiprocessor failed";
    }
    CHECK_HOST(cus >= 1 && occ >= 1) << "kernel cannot reside on device: cus=" << cus << " occ=" << occ;
    int active_cus = 1;
    const char* hsa_mask = std::getenv("HSA_CU_MASK");
    const char* global_mask = std::getenv("ROC_GLOBAL_CU_MASK");
    if ((hsa_mask == nullptr || hsa_mask[0] == '\0') && (global_mask == nullptr || global_mask[0] == '\0')) {
      const auto stream = static_cast<hipStream_t>(::TVMFFIEnvGetStream(dev.device_type, dev.device_id));
      const uint32_t mask_words = static_cast<uint32_t>((cus + 31) / 32);
      if (mask_words <= 32) {
        uint32_t cu_mask[32] = {};
        if (hipExtStreamGetCUMask(stream, mask_words, cu_mask) == hipSuccess) {
          int masked_cus = 0;
          for (uint32_t w = 0; w < mask_words; ++w) {
            uint32_t word = cu_mask[w];
            const int rem = cus - static_cast<int>(w * 32);
            if (rem < 32) word &= (1u << rem) - 1u;
            masked_cus += __builtin_popcount(word);
          }
          if (masked_cus > 0) active_cus = masked_cus < cus ? masked_cus : cus;
        }
      }
    }
    const int64_t max_resident = static_cast<int64_t>(active_cus);
    return static_cast<uint32_t>(n_rows < max_resident ? n_rows : max_resident);
  }

  static int64_t grid_size(const tvm::ffi::TensorView scores) {
    using namespace host;
    using namespace dcp_topk_gather_hip_detail;
    auto rows = SymbolicSize{"rows"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA, kDLROCM>();
    TensorMatcher({rows, kTopK}).with_dtype<float>().with_device(device).verify(scores);
    return static_cast<int64_t>(resolve_grid(rows.unwrap(), device.unwrap()));
  }

  static void
  run(const tvm::ffi::TensorView scores,
      const tvm::ffi::TensorView positions,
      const tvm::ffi::TensorView global_lens,
      const tvm::ffi::TensorView page_table,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView out_len,
      const int64_t comm,
      const tvm::ffi::TensorView data_ptrs,
      const int64_t data_offset,
      const int64_t data_bytes,
      const tvm::ffi::TensorView state,
      const int64_t span) {
    using namespace host;
    using namespace dcp_topk_gather_hip_detail;
    auto rows = SymbolicSize{"rows"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA, kDLROCM>();
    TensorMatcher({rows, kTopK})  //
        .with_dtype<float>()
        .with_device(device)
        .verify(scores);
    TensorMatcher({rows, kTopK})  //
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(positions)
        .verify(out);
    TensorMatcher({rows})  //
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(out_len);
    TensorMatcher({-1})  //
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(global_lens);
    TensorMatcher({-1, -1})  //
        .with_strides({-1, 1})
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(page_table);
    TensorMatcher({kWorld})  //
        .with_dtype<int64_t>()
        .with_device<kDLCPU>()
        .verify(data_ptrs);
    TensorMatcher({kMaxRows + 1})  //
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(state);

    const int64_t n_rows = rows.unwrap();
    const DLDevice dev = device.unwrap();
    CHECK_HOST(n_rows >= 1 && n_rows <= kMaxRows) << "rows " << n_rows << " out of [1, " << kMaxRows << "]";
    CHECK_HOST(global_lens.size(0) >= n_rows && page_table.size(0) >= n_rows) << "one length and page row per row";
    CHECK_HOST(data_offset >= 0 && data_offset % alignof(uint4) == 0) << "data_offset must be 16-byte aligned";
    // dcp_a2a_hip.py sizes the region; a layout change here must resize it there
    CHECK_HOST(data_bytes == 2 * kHalfWords * static_cast<int64_t>(sizeof(uint32_t)))
        << "top-k IPC region is " << data_bytes << " bytes, the kernel needs " << 2 * kHalfWords * 4;
    const uint32_t grid = resolve_grid(n_rows, dev);

    auto* communicator = reinterpret_cast<aiter::CustomAllreduce*>(comm);
    CHECK_HOST(communicator->world_size_ == kWorld) << "DCP top-k gather requires world_size == 8";

    const auto* dptrs = static_cast<const int64_t*>(data_ptrs.data_ptr());
    Params params{
        .scores = static_cast<const float*>(scores.data_ptr()),
        .positions = static_cast<const int32_t*>(positions.data_ptr()),
        .global_lens = static_cast<const int32_t*>(global_lens.data_ptr()),
        .page_table = static_cast<const int32_t*>(page_table.data_ptr()),
        .page_table_stride = page_table.stride(0),
        .out = static_cast<int32_t*>(out.data_ptr()),
        .out_len = static_cast<int32_t*>(out_len.data_ptr()),
        .data = {},
        .flags = {},
        .state = static_cast<int32_t*>(state.data_ptr()),
        .rows = static_cast<int32_t>(n_rows),
        .rank = communicator->rank_,
        .span = static_cast<int32_t>(span),
    };
    for (int i = 0; i < kWorld; ++i) {
      params.data[i] = reinterpret_cast<uint32_t*>(reinterpret_cast<char*>(dptrs[i]) + data_offset);
      params.flags[i] =
          reinterpret_cast<uint32_t*>(reinterpret_cast<char*>(communicator->sg_.signals[i]) + sizeof(aiter::Signal));
    }
    LaunchKernel(grid, kThreads, dev)(dcp_topk_gather_kernel, params);
  }
};

}  // namespace sglang
