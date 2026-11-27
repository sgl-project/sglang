# SPDX-License-Identifier: Apache-2.0
"""``topk_exchange.cuh`` of sgl-nvidia-mega 1e30b78 (sgl_nvidia_mega/kimi_k31/sm103/dsa/topk_exchange.cuh), verbatim, as a
Python string: SGLang's Python source overlay carries only .py files, so the JIT header ships as text and
``_cuh.materialize`` writes it, content-addressed, under SGLang's JIT cache before ``load_jit`` compiles it.
Vendored in ARIA R4-MV's layout (tasks 4dcca787, fc69eb7c); see ``sglang.srt._vendor.sgl_nvidia_mega``."""

NAME = "topk_exchange.cuh"
SHA256 = "abe62b83a834491c1584fd289fe3beb04e75db19874a9cfb82c76945bb07bacd"

SOURCE = r'''// SPDX-License-Identifier: Apache-2.0
// Adapted from radixark/sglang-k31#307 (ae49e67d51d5,
// python/sglang/kernels/jit/csrc/dsa/dcp_topk_exchange.cuh), whose design follows vLLM's
// CuTe DSL kernels vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/dsa/{indexer,
// topk_exchange}.py (vllm-project/vllm@78e9a0c28093, Apache-2.0). Changes from #307: the
// order key maps -0 to +0 (SGLang's dcp_topk_merge.cuh / top-k mode 2 tie key, so the
// selected set is the stock one also where a row's threshold falls on a zero score), and
// a peer wait faults after the megakernel's build deadline instead of a fixed 120 s.
//
// DSA decode context parallelism (DCP): the global top-k as a local top-k whose
// epilogue pushes its candidates over NVLink, then an exact merge launched early
// by PDL (vLLM's IndexerLocalTopk -> ExchangeMerge chain, on SGLang's fp32
// logits and its exact merge, sglang jit/csrc/dsa/dcp_topk_merge.cuh).
//
// The selected set is DcpTopKMerge's: the global top-k of the row's keys under
// the 64-bit order key = (order-preserving fp32 score bits << 32) | ~global
// position (score descending, then position ascending), exact through the same
// certificate and fallback. What changes is where each step runs:
//
//   local_topk_push_kernel (one 1024-thread CTA per row, PDL): waits for the
//     logits, lets the merge launch, reads its row once into registers and
//     selects this rank's top-kCandK directly (instead of a full local top-k):
//     a bound from the per-thread maxima (vLLM's pass 0: each warp's kSel-th
//     largest maximum, the smallest over the warps; >= kCandK keys reach it),
//     the keys at or above it in a shared list, the exact kCandK-th of those
//     (a coarse fp16-bin histogram, as the production top-k, then the
//     threshold bin's keys ranked exactly). The selected entries
//     (dcp_topk_merge.cuh's format: score bits << 32 | position << 8 | tag)
//     are multicast as 16-byte pairs into every rank's slot, with a tagged
//     count header. A row of at most kCandK keys sends all of them.
//   exchange_merge_kernel (one 1024-thread CTA per row, 4 warps per rank,
//     launched while the local kernel still runs): stages this rank's page
//     ids, polls the headers and the candidates, selects the k-th key t*,
//     checks dcp_topk_merge.cuh's certificate, and writes this rank's keys
//     >= t* both as widened KV slots (DcpTopKMerge's output) and as local KV
//     rows with their count (what dcp_localize_compact computes).
//
// Certificate fallback (rare: a rank whose candidates all reach t* may hold
// more of the global top-k): every rank sees the same candidates, so all agree
// on the failed set. A failed rank computes its full local top-kTopK from its
// logits inside the merge and stores it, tagged, into its own rescue slot;
// every rank then reads the failed ranks' rescue slots over NVLink (peer
// pointers) and selects t* again over the union, as dcp_topk_merge.cuh does.
// The certificate is exact for any candidate set that holds every key >= some
// bound of its rank (a rank that sent a key below t* sent every key >= t*).
//
// Buffer (uint64 entries, symmetric over the DCP group):
//   [2 parities][max_rows][kNumRanks][2 + kCandK]   header block, candidates
//   [2 parities][max_rows][kTopK]                    this rank's rescue slot
// A per-row call counter c (bumped by the merge once the local kernel of this
// call has completed) gives the tag c % 255 + 1 and the parity c & 1; the reuse
// argument is dcp_topk_merge.cuh's.
//
// Output order: this rank's selected keys in its candidate order (a function
// of the logits only, so deterministic), not DcpTopKMerge's order; the set and
// the count are identical.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/distributed/ptx.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cstdio>
#include <cuda_fp16.h>

namespace sglang {

namespace dcp_topk_exchange {

constexpr uint32_t kEmptyPos = 0xFFFFFFu;  // 24-bit position field of an empty entry
constexpr int kMaxWarps = 32;

constexpr int kCoarseBins = 4096;  // 12-bit coarse bins (fp16 score bits), as the production top-k

struct Smem {
  int hist[2][256];
  int warp_sum[kMaxWarps];
  int block_total;
  int digit, above, cnt;
  uint64_t min_key;
  int count;
  int wkept[kMaxWarps];
  uint32_t wbound[kMaxWarps];
  uint32_t bound;
  int counts[16];
};

// Shared memory of the coarse select: its histogram and the threshold bin's keys.
template <int kList>
struct CoarseSmem {
  int hist[kCoarseBins];
  uint64_t list[kList];
};

// order-preserving fp32 -> uint32 with -0 equal to +0 (dcp_topk_merge.cuh's
// extract_tie_key, as top-k mode 2 orders the stock candidates)
SGL_DEVICE uint32_t ord32(float x) {
  const uint32_t bits = __float_as_uint(x == 0.0f ? 0.0f : x);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// (score bits, global position) -> the merge's 64-bit key; 0 for an empty slot
SGL_DEVICE uint64_t make_topk_key(int32_t score_bits, int32_t pos) {
  if (pos < 0) return 0;
  return (static_cast<uint64_t>(ord32(__int_as_float(score_bits))) << 32) | ~static_cast<uint32_t>(pos);
}

SGL_DEVICE uint64_t pack_entry(int32_t score_bits, int32_t pos, uint64_t tag) {
  const uint32_t p = pos >= 0 ? static_cast<uint32_t>(pos) : kEmptyPos;
  return (static_cast<uint64_t>(static_cast<uint32_t>(score_bits)) << 32) | (static_cast<uint64_t>(p) << 8) | tag;
}

// Two self-tagged entries in one 16-byte multicast store (each 8-byte half
// carries its own tag, so a reader checks the halves independently).
SGL_DEVICE void multimem_store_pair(uint64_t* mc_ptr, uint64_t e0, uint64_t e1) {
  asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%4], {%0, %1, %2, %3};"
               :
               : "f"(__uint_as_float(static_cast<uint32_t>(e0))),
                 "f"(__uint_as_float(static_cast<uint32_t>(e0 >> 32))),
                 "f"(__uint_as_float(static_cast<uint32_t>(e1))),
                 "f"(__uint_as_float(static_cast<uint32_t>(e1 >> 32))),
                 "l"(mc_ptr)
               : "memory");
}

// a rank's candidate count, tagged: (count << 32) | tag
SGL_DEVICE uint64_t pack_header(int count, uint64_t tag) {
  return (static_cast<uint64_t>(static_cast<uint32_t>(count)) << 32) | tag;
}

SGL_DEVICE uint64_t entry_key(uint64_t e) {
  const uint32_t p = static_cast<uint32_t>(e >> 8) & kEmptyPos;
  return p == kEmptyPos ? 0 : make_topk_key(static_cast<int32_t>(e >> 32), static_cast<int32_t>(p));
}

SGL_DEVICE int64_t globaltimer() {
  int64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// Exclusive prefix sum over the CTA (one value per thread); `total` is the CTA sum.
template <int kWarps>
SGL_DEVICE int block_exclusive_sum(int v, int& total, Smem& s) {
  const uint32_t lane = device::get_lane_id();
  const int warp = threadIdx.x / 32;
  const int incl = device::warp::inclusive_sum(v, lane);
  if (lane == 31) s.warp_sum[warp] = incl;
  __syncthreads();
  if (warp == 0) {  // one warp scans the warp totals
    const int w = lane < kWarps ? s.warp_sum[lane] : 0;
    const int wi = device::warp::inclusive_sum(w, lane);
    if (lane < kWarps) s.warp_sum[lane] = wi - w;
    if (lane == 31) s.block_total = wi;
  }
  __syncthreads();
  const int before = s.warp_sum[warp];
  total = s.block_total;
  __syncthreads();
  return before + incl - v;
}

// The rem-th largest key (rem >= 1) among the keys visited by `visit(f)`:
// dcp_topk_merge.cuh's select_kth (8-bit radix rounds from the top byte, stop
// once the chosen bucket is exactly the remaining quota and return its smallest
// key), with one change: the lanes of a warp whose digit is the first hitting
// lane's add once (ballot + shuffle), since the top keys of a row share their
// top bytes and per-key shared atomics on one bin serialize. `visit` must call
// f the same number of times on every lane of a warp (k = 0 for an absent key).
template <class Visit>
SGL_DEVICE uint64_t select_kth(Visit visit, int rem, Smem& s) {
  if (rem < 1) return 0;
  const int tid = threadIdx.x, warp = tid / 32;
  const uint32_t lane = device::get_lane_id();
  for (int i = tid; i < 256; i += blockDim.x) {
    s.hist[0][i] = 0;
    s.hist[1][i] = 0;
  }
  __syncthreads();
  uint64_t prefix = 0;
  int b = 0;
  for (int shift = 56; shift >= 0; shift -= 8, b ^= 1) {
    int* h = s.hist[b];
    visit([&](uint64_t k) {
      const bool hit = k != 0 && (shift == 56 || (k >> (shift + 8)) == prefix);
      const uint32_t d = static_cast<uint32_t>((k >> shift) & 255);
      const uint32_t hits = __ballot_sync(0xFFFFFFFFu, hit);
      if (hits != 0) {
        const uint32_t src = __ffs(hits) - 1;
        const uint32_t d0 = __shfl_sync(0xFFFFFFFFu, d, src);
        const uint32_t same = __ballot_sync(0xFFFFFFFFu, hit && d == d0);
        if (lane == src) atomicAdd(&h[d0], __popc(same));
        if (hit && d != d0) atomicAdd(&h[d], 1);
      }
    });
    for (int i = tid; i < 256; i += blockDim.x)
      s.hist[b ^ 1][i] = 0;  // its last reader finished before the previous round's last barrier
    __syncthreads();
    if (warp == 0) {
      int c[8], tot = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        c[i] = h[255 - (lane * 8 + i)];
        tot += c[i];
      }
      int run = device::warp::inclusive_sum(tot, lane) - tot;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int excl = run;
        run += c[i];
        if (run >= rem && excl < rem) {
          s.digit = 255 - (lane * 8 + i);
          s.above = excl;
          s.cnt = c[i];
          s.min_key = ~uint64_t{0};
        }
      }
    }
    __syncthreads();
    rem -= s.above;
    prefix = (prefix << 8) | static_cast<uint64_t>(s.digit);
    if (s.cnt == rem) {
      const uint64_t pre = prefix;
      uint64_t mk = ~uint64_t{0};
      visit([&](uint64_t k) {
        if (k && (k >> shift) == pre) mk = k < mk ? k : mk;
      });
      mk = device::warp::reduce_min(mk);
      if (lane == 0) atomicMin(reinterpret_cast<unsigned long long*>(&s.min_key), mk);
      __syncthreads();
      return s.min_key;
    }
  }
  return prefix;
}

// Poll kPer entries (stride `step` from `src`; those in `mask`) until all carry `tag`;
// fault (trap) when a peer has not written them within deadline_ns.
template <int kPer>
SGL_DEVICE void poll_tagged(
    const uint64_t* src,
    int step,
    uint64_t tag,
    int64_t deadline_ns,
    uint64_t (&v)[kPer],
    unsigned mask = (1u << kPer) - 1) {
  unsigned pending = mask;
  int64_t start = 0;
  while (true) {
#pragma unroll
    for (int j = 0; j < kPer; ++j)
      if (pending >> j & 1) v[j] = device::ptx::load_relaxed_sys(src + j * step);
#pragma unroll
    for (int j = 0; j < kPer; ++j)
      if ((v[j] & 255) == tag) pending &= ~(1u << j);
    if (!pending) return;
    if (start == 0) {
      start = globaltimer();
    } else if (globaltimer() - start > deadline_ns) {
      printf(
          "dcp_topk_exchange: peer entries never arrived (block %d thread %d tag %d)\n",
          blockIdx.x,
          threadIdx.x,
          static_cast<int>(tag));
      __trap();
    }
  }
}

// 12-bit coarse bin of a key's score (the fp16-rounded score's order-preserving
// bits, the production top-k's extract_coarse_bin<12>): non-decreasing in the
// key, so every key in a higher bin is larger than every key in a lower one.
SGL_DEVICE uint32_t coarse_bin(uint64_t k) {
  const uint32_t o = static_cast<uint32_t>(k >> 32);
  const uint32_t bits = (o & 0x80000000u) ? (o & 0x7FFFFFFFu) : ~o;  // inverse of ord32
  const uint32_t h = __half_as_ushort(__float2half_rn(__uint_as_float(bits)));
  const uint32_t o16 = (h & 0x8000u) ? (~h & 0xFFFFu) : (h | 0x8000u);
  return o16 >> 4;
}

// Coarse histogram of the visited keys (absent keys are 0), the lanes of a warp
// in the first hitting lane's bin adding once.
template <int kThreads, class Visit>
SGL_DEVICE void coarse_histogram(Visit visit, int* hist) {
  const uint32_t lane = device::get_lane_id();
  for (int i = threadIdx.x; i < kCoarseBins; i += kThreads)
    hist[i] = 0;
  __syncthreads();
  visit([&](uint64_t k) {
    const bool hit = k != 0;
    const uint32_t b = coarse_bin(k);
    const uint32_t hits = __ballot_sync(0xFFFFFFFFu, hit);
    if (hits != 0) {
      const uint32_t src = __ffs(hits) - 1;
      const uint32_t b0 = __shfl_sync(0xFFFFFFFFu, b, src);
      const uint32_t same = __ballot_sync(0xFFFFFFFFu, hit && b == b0);
      if (lane == src) atomicAdd(&hist[b0], __popc(same));
      if (hit && b != b0) atomicAdd(&hist[b], 1);
    }
  });
  __syncthreads();
}

// The bin holding the want-th largest key (1 <= want <= keys): s.digit, the
// keys above it s.above, its count s.cnt. Warp w scans a contiguous block of
// bins top-down, lane by lane (consecutive bins: no bank conflicts).
template <int kThreads>
SGL_DEVICE void coarse_threshold(const int* hist, int want, Smem& s) {
  constexpr int kWarps = kThreads / 32;
  constexpr int kSpan = kCoarseBins / kWarps;  // bins per warp
  constexpr int kRounds = kSpan / 32;
  const int tid = threadIdx.x, warp = tid / 32;
  const uint32_t lane = device::get_lane_id();
  const int top = kCoarseBins - 1 - warp * kSpan;  // this warp's highest bin
  int c[kRounds], tot = 0;
#pragma unroll
  for (int i = 0; i < kRounds; ++i) {
    c[i] = hist[top - 32 * i - static_cast<int>(lane)];
    tot += c[i];
  }
  tot = device::warp::reduce_sum(tot);
  if (lane == 0) s.warp_sum[warp] = tot;
  __syncthreads();
  if (warp == 0) {
    const int w = lane < kWarps ? s.warp_sum[lane] : 0;
    const int wi = device::warp::inclusive_sum(w, lane);
    if (lane < kWarps) s.warp_sum[lane] = wi - w;
  }
  __syncthreads();
  int run = s.warp_sum[warp];  // keys in the bins above this warp's block
  if (run < want && want <= run + tot) {
#pragma unroll
    for (int i = 0; i < kRounds; ++i) {
      const int incl = device::warp::inclusive_sum(c[i], lane);
      const int round = __shfl_sync(0xFFFFFFFFu, incl, 31);
      if (run < want && want <= run + round) {
        const int excl = run + incl - c[i];
        if (excl < want && want <= excl + c[i]) {
          s.digit = top - 32 * i - static_cast<int>(lane);
          s.above = excl;
          s.cnt = c[i];
        }
      }
      run += round;
    }
  }
  if (tid == 0) s.count = 0;
  __syncthreads();
}

// Append the visited keys of bin `bin` to list (warp-aggregated; order not
// kept). The caller syncs before reading list.
template <class Visit>
SGL_DEVICE void collect_bin(Visit visit, uint32_t bin, uint64_t* list, Smem& s) {
  const uint32_t lane = device::get_lane_id();
  visit([&](uint64_t k) {
    const bool tie = k != 0 && coarse_bin(k) == bin;
    const uint32_t m = __ballot_sync(0xFFFFFFFFu, tie);
    if (m != 0) {
      int base = 0;
      if (lane == static_cast<uint32_t>(__ffs(m) - 1)) base = atomicAdd(&s.count, __popc(m));
      base = __shfl_sync(0xFFFFFFFFu, base, __ffs(m) - 1);
      if (tie) list[base + __popc(m & ((1u << lane) - 1))] = k;
    }
  });
}

// rank r (0 = largest) of each of the n <= kThreads distinct keys in list:
// thread i < n handles list[i]; f(r, key) for those with r < need.
template <class F>
SGL_DEVICE void rank_ties(const uint64_t* list, int n, int need, F f) {
  if (static_cast<int>(threadIdx.x) < n) {
    const uint64_t mk = list[threadIdx.x];
    int r = 0;
    for (int j = 0; j < n; ++j)
      r += list[j] > mk;
    if (r < need) f(r, mk);
  }
}

// The want-th largest of the visited keys (exact; 1 <= want <= keys): one
// coarse histogram pass, then the keys of the threshold bin ranked exactly
// (select_kth over the bin, or over everything when the bin overflows).
template <int kThreads, int kList, class Visit>
SGL_DEVICE uint64_t coarse_select(Visit visit, int want, CoarseSmem<kList>& cs, Smem& s) {
  coarse_histogram<kThreads>(visit, cs.hist);
  coarse_threshold<kThreads>(cs.hist, want, s);
  const uint32_t bin = s.digit;
  const int need = want - s.above, cnt = s.cnt;
  if (cnt > kList) return select_kth(visit, want, s);
  collect_bin(visit, bin, cs.list, s);
  __syncthreads();
  if (cnt > kThreads) {
    const auto visit_list = [&](auto f) {
      for (int base = 0; base < cnt; base += kThreads) {
        const int e = base + threadIdx.x;
        f(e < cnt ? cs.list[e] : uint64_t{0});
      }
    };
    return select_kth(visit_list, need, s);
  }
  rank_ties(cs.list, cnt, need, [&](int r, uint64_t k) {
    if (r == need - 1) s.min_key = k;
  });
  __syncthreads();
  return s.min_key;
}

// One row of fp32 logits (this rank's local positions 0 .. n-1): the first
// kCache * kThreads in registers, the rest re-read per pass. Every lane of a
// warp makes the same number of calls (absent keys are 0), as select_kth needs.
template <int kThreads, int kCache>
struct RowKeys {
  float v[kCache > 0 ? kCache : 1];
  const float* score;
  int n;

  SGL_DEVICE void load(const float* row_score, int len) {
    score = row_score;
    n = len;
#pragma unroll
    for (int i = 0; i < kCache; ++i) {
      const int l = threadIdx.x + i * kThreads;
      v[i] = l < n ? row_score[l] : 0.0f;
    }
  }

  // key of local position l: order-preserving score bits, then ~l (within one
  // rank, ~l orders positions as ~(l * world + rank) does)
  SGL_DEVICE static uint64_t key(float x, int l) {
    return (static_cast<uint64_t>(ord32(x)) << 32) | ~static_cast<uint32_t>(l);
  }

  // f(key, l, score) over every slot of this thread; key 0 past n
  template <class F>
  SGL_DEVICE void for_each(F f) const {
#pragma unroll
    for (int i = 0; i < kCache; ++i) {
      const int l = threadIdx.x + i * kThreads;
      f(l < n ? key(v[i], l) : uint64_t{0}, l, v[i]);
    }
    for (int base = kCache * kThreads; base < n; base += kThreads) {
      const int l = base + threadIdx.x;
      const float x = l < n ? score[l] : 0.0f;
      f(l < n ? key(x, l) : uint64_t{0}, l, x);
    }
  }

  template <class F>
  SGL_DEVICE void visit(F f) const {
    for_each([&](uint64_t k, int, float) { f(k); });
  }
};

// Write the rank's selected keys (key >= t; every key when t == 0 and all are
// taken) in thread order through emit(slot, l, score); returns the count.
template <int kThreads, class Keys, class Emit>
SGL_DEVICE int compact_selected(const Keys& keys, uint64_t t, Emit emit, Smem& s) {
  int mine = 0;
  keys.for_each([&](uint64_t k, int, float) { mine += k != 0 && k >= t; });
  int total;
  int at = block_exclusive_sum<kThreads / 32>(mine, total, s);
  keys.for_each([&](uint64_t k, int l, float x) {
    if (k != 0 && k >= t) emit(at++, l, x);
  });
  return total;
}

struct LocalParams {
  const float* __restrict__ logits;  // [rows, >= width] this rank's scores
  int64_t logits_stride;
  int32_t width;                           // logits.shape[1]: no read at or past it
  const int32_t* __restrict__ local_lens;  // [rows]
  const int64_t* __restrict__ counters;    // [max_rows] calls per row slot (bumped by the merge)
  uint64_t* mc_buffer;                     // multicast address of the symmetric buffer
  int32_t rank;
  int32_t max_rows;
};

// Candidate slot of one rank and row: a 16-byte block with the tagged count,
// then the rank's top-kCandK (kCandCap == kCandK) as tagged entries.
template <int kNumRanks, int kCandK, int kCandCap, int kThreads, int kCache>
__global__ void __launch_bounds__(kThreads) local_topk_push_kernel(const __grid_constant__ LocalParams p) {
  constexpr int kTieList = 1024;  // the fallback select's threshold-bin keys
  constexpr int kWarps = kThreads / 32;
  constexpr int kSel = (kCandK + kWarps - 1) / kWarps;
  constexpr int kList = 2048;  // keys at or above the bound, in shared memory
  static_assert(kSel <= 32 && kCandCap == kCandK && kList % kThreads == 0);
  __shared__ Smem s;
  __shared__ CoarseSmem<kTieList> cs;
  __shared__ uint64_t s_push[kCandCap];
  __shared__ uint64_t s_list[kList];
  const int row = blockIdx.x, tid = threadIdx.x, warp = tid / 32;
  const uint32_t lane = device::get_lane_id();
  // logits (the indexer) and counters (the previous merge) are upstream
  device::PDLWaitPrimary<true>();
  // the merge may start polling now
  device::PDLTriggerSecondary<true>();
  const int64_t c = p.counters[row];
  const uint64_t tag = static_cast<uint64_t>(c % 255) + 1;
  const int64_t base = ((c & 1) * p.max_rows + row) * (static_cast<int64_t>(kNumRanks) * (kCandCap + 2));
  uint64_t* const head = p.mc_buffer + base + static_cast<int64_t>(p.rank) * (kCandCap + 2);
  uint64_t* const dst = head + 2;  // 16-byte aligned: entries go out in pairs
  const int n = max(min(p.local_lens[row], p.width), 0);
  const float* const score = p.logits + static_cast<int64_t>(row) * p.logits_stride;
  const auto entry = [&](int l, float x) { return pack_entry(__float_as_int(x), l * kNumRanks + p.rank, tag); };
  // stage, then the CTA writes the staged entries out as 16-byte pairs
  const auto push = [&](int e, int l, float x) { s_push[e] = entry(l, x); };
  const auto flush = [&](int total) {
    __syncthreads();
    for (int i = tid; 2 * i < total; i += kThreads)
      multimem_store_pair(dst + 2 * i, s_push[2 * i], 2 * i + 1 < total ? s_push[2 * i + 1] : pack_entry(0, -1, tag));
    if (tid == 0) device::ptx::multimem_store_relaxed(head, pack_header(total, tag));
  };

  if (n <= kCandK) {
    // every key: positions in order
    for (int i = tid; 2 * i < n; i += kThreads) {
      const int l = 2 * i;
      multimem_store_pair(dst + l, entry(l, score[l]), l + 1 < n ? entry(l + 1, score[l + 1]) : pack_entry(0, -1, tag));
    }
    if (tid == 0) device::ptx::multimem_store_relaxed(head, pack_header(n, tag));
    return;
  }

  // n > kCandK. Order-preserving score bits in registers (local position tid +
  // i * kThreads; 0 where absent); past kCache * kThreads re-read from global.
  uint32_t o[kCache];
  uint32_t mymax = 0;
#pragma unroll
  for (int i = 0; i < kCache; ++i) {
    const int l = tid + i * kThreads;
    o[i] = l < n ? ord32(score[l]) : 0u;
    mymax = o[i] > mymax ? o[i] : mymax;
  }
  for (int l = kCache * kThreads + tid; l < n; l += kThreads) {
    const uint32_t x = ord32(score[l]);
    mymax = x > mymax ? x : mymax;
  }
  // Bound (vLLM IndexerLocalTopk pass 0): each warp's kSel-th largest
  // per-thread maximum (bitonic across the lanes); bound = the smallest over
  // the warps. kSel lanes of every warp hold a key whose score bits are >=
  // bound, so >= kCandK keys are, and the rank's top-kCandK are among them.
  // (A warp with fewer than kSel keys gives bound 0: every key.)
  uint32_t v = mymax;
#pragma unroll
  for (int kk = 2; kk <= 32; kk <<= 1) {
#pragma unroll
    for (int j = kk >> 1; j > 0; j >>= 1) {
      const uint32_t w = __shfl_xor_sync(0xFFFFFFFFu, v, j);
      const bool take_max = ((lane & j) == 0) == ((lane & kk) == 0);  // descending
      v = take_max ? max(v, w) : min(v, w);
    }
  }
  if (lane == static_cast<uint32_t>(kSel - 1)) s.wbound[warp] = v;
  __syncthreads();
  if (warp == 0) {
    uint32_t b = lane < static_cast<uint32_t>(kWarps) ? s.wbound[lane] : 0xFFFFFFFFu;
#pragma unroll
    for (int j = 16; j > 0; j >>= 1)
      b = min(b, __shfl_xor_sync(0xFFFFFFFFu, b, j));
    if (lane == 0) s.bound = b;
  }
  __syncthreads();
  const uint32_t bound = s.bound;
  int mine = 0;
#pragma unroll
  for (int i = 0; i < kCache; ++i)
    mine += tid + i * kThreads < n && o[i] >= bound;
  for (int l = kCache * kThreads + tid; l < n; l += kThreads)
    mine += ord32(score[l]) >= bound;
  int total;
  int at = block_exclusive_sum<kWarps>(mine, total, s);
  if (total <= kList) {
    // the keys at or above the bound, in thread order; the exact kCandK-th of
    // them; the selected in list order
#pragma unroll
    for (int i = 0; i < kCache; ++i) {
      const int l = tid + i * kThreads;
      if (l < n && o[i] >= bound) s_list[at++] = (static_cast<uint64_t>(o[i]) << 32) | ~static_cast<uint32_t>(l);
    }
    for (int l = kCache * kThreads + tid; l < n; l += kThreads) {
      const uint32_t x = ord32(score[l]);
      if (x >= bound) s_list[at++] = (static_cast<uint64_t>(x) << 32) | ~static_cast<uint32_t>(l);
    }
    __syncthreads();
    constexpr int kPerList = kList / kThreads;
    const auto visit_list = [&](auto f) {
#pragma unroll
      for (int j = 0; j < kPerList; ++j) {
        const int e = tid + j * kThreads;
        f(e < total ? s_list[e] : uint64_t{0});
      }
    };
    const uint64_t t = coarse_select<kThreads, kTieList>(visit_list, kCandK, cs, s);
    int sel = 0;
#pragma unroll
    for (int j = 0; j < kPerList; ++j) {
      const int e = tid + j * kThreads;
      sel += e < total && s_list[e] >= t;
    }
    int n_sel;
    int out = block_exclusive_sum<kWarps>(sel, n_sel, s);
#pragma unroll
    for (int j = 0; j < kPerList; ++j) {
      const int e = tid + j * kThreads;
      if (e < total && s_list[e] >= t) {
        const uint64_t k = s_list[e];
        const uint32_t ok = static_cast<uint32_t>(k >> 32);
        const uint32_t bits = (ok & 0x80000000u) ? (ok & 0x7FFFFFFFu) : ~ok;  // inverse of ord32
        push(out++, static_cast<int>(~static_cast<uint32_t>(k)), __uint_as_float(bits));
      }
    }
    flush(kCandK);
    return;
  }
  // too many keys at the bound (e.g. a row of equal logits): the exact
  // top-kCandK (every key >= its kCandK-th key)
  RowKeys<kThreads, 0> keys;  // re-read per pass: keeps the main path's registers
  keys.load(score, n);
  const uint64_t t = coarse_select<kThreads, kTieList>([&](auto f) { keys.visit(f); }, kCandK, cs, s);
  compact_selected<kThreads>(keys, t, push, s);
  flush(kCandK);
}

struct MergeParams {
  uint64_t* __restrict__ buffer;          // this rank's symmetric buffer
  const int64_t* __restrict__ peer_ptrs;  // [kNumRanks] the buffer of each rank
  int64_t* __restrict__ counters;         // [max_rows]
  const int32_t* __restrict__ global_lens;
  const int32_t* __restrict__ local_lens;
  const float* __restrict__ logits;  // the local kernel's input (rescue of a failed certificate)
  int64_t logits_stride;
  int32_t width;
  const int32_t* __restrict__ page_table;  // [>= ceil(rows / rows_per_table_row), pages] this rank's page ids
  int64_t page_table_stride;
  int32_t rows_per_table_row;  // consecutive rows that read one page-table row (a request's query rows)
  int32_t* __restrict__ out_slots;       // [rows, kTopK] widened slots (DcpTopKMerge's output), -1 after
  int32_t* __restrict__ out_local;       // [rows, kTopK] local KV rows (dcp_localize_compact's), -1 after
  int32_t* __restrict__ out_lens;        // [rows] this rank's selected keys
  int32_t* __restrict__ fallback;        // [rows] 1 when the certificate failed
  uint64_t* __restrict__ union_scratch;  // [max_rows, kNumRanks * kTopK]
  int32_t rank;
  int32_t span;       // page_size * kNumRanks
  int32_t page_size;  // tokens per page of this rank's index shard
  int32_t max_rows;
  int64_t deadline_ns;  // a peer wait longer than this faults
};

template <int kNumRanks, int kTopK, int kCandCap, int kThreads>
__global__ void __launch_bounds__(kThreads) exchange_merge_kernel(const __grid_constant__ MergeParams p) {
  static_assert(kNumRanks == 8 || kNumRanks == 16, "8 or 16 ranks");
  constexpr int kWarps = kThreads / 32;
  constexpr int kWPR = kWarps / kNumRanks;  // warps per rank
  static_assert(kWPR >= 1 && kWarps % kNumRanks == 0);
  static_assert(kCandCap % (32 * kWPR) == 0 && kTopK % kThreads == 0 && kCandCap <= kTopK);
  constexpr int kPerLane = kCandCap / (32 * kWPR);  // candidate slots per lane
  static_assert(kPerLane <= 32);
  constexpr int kPerThread = kTopK / kThreads;  // rescue entries per thread
  constexpr int64_t kCandSlot = static_cast<int64_t>(kNumRanks) * (kCandCap + 2);
  constexpr int kMergeList = 1024;
  constexpr int kPtCache = 4096;  // this rank's page ids of the row, staged while the candidates travel
  __shared__ Smem s;
  __shared__ CoarseSmem<kMergeList> cs;
  __shared__ int32_t s_pt[kPtCache];

  const int row = blockIdx.x, tid = threadIdx.x, warp = tid / 32;
  const int q_of = warp / kWPR, sub = warp % kWPR;  // this warp's rank and its part of that rank's candidates
  const uint32_t lane = device::get_lane_id();
  // Launched while the local kernel runs: the counter was written by the
  // previous merge, which completed before the local kernel's PDL wait.
  const int64_t c = p.counters[row];
  const uint64_t tag = static_cast<uint64_t>(c % 255) + 1;
  const int64_t parity_row = (c & 1) * p.max_rows + row;
  const int64_t cand_base = parity_row * kCandSlot;
  const int64_t rescue_base = 2LL * p.max_rows * kCandSlot + parity_row * kTopK;

  // ---- this rank's page ids of the row (metadata: upstream of the indexer) ----
  const int32_t* const pt = p.page_table + static_cast<int64_t>(row / p.rows_per_table_row) * p.page_table_stride;
  const int own_len = max(min(p.local_lens[row], p.width), 0);
  const int own_pages = (own_len + p.page_size - 1) / p.page_size;
  const bool pt_cached = own_pages <= kPtCache;
  if (pt_cached) {
    for (int i = tid; i < own_pages; i += kThreads)
      s_pt[i] = pt[i];
  }

  // ---- rank q's candidates (warps q * kWPR .. q * kWPR + kWPR - 1): its
  // header (the count), then entry e = sub * 32 + lane + i * 32 * kWPR < count ----
  const uint64_t* const slot = p.buffer + cand_base + static_cast<int64_t>(q_of) * (kCandCap + 2);
  uint64_t hdr[1];
  poll_tagged<1>(slot, 0, tag, p.deadline_ns, hdr);
  const int cnt_q = static_cast<int>(hdr[0] >> 32);
  unsigned mask = 0;
#pragma unroll
  for (int i = 0; i < kPerLane; ++i)
    mask |= static_cast<unsigned>(sub * 32 + static_cast<int>(lane) + i * 32 * kWPR < cnt_q) << i;
  uint64_t cand[kPerLane];
  poll_tagged<kPerLane>(slot + 2 + sub * 32 + lane, 32 * kWPR, tag, p.deadline_ns, cand, mask);
#pragma unroll
  for (int i = 0; i < kPerLane; ++i)
    cand[i] = (mask >> i & 1) ? entry_key(cand[i]) : uint64_t{0};
  if (sub == 0 && lane == 0) s.counts[q_of] = cnt_q;
  __syncthreads();
  int n_cand = 0;
#pragma unroll
  for (int q = 0; q < kNumRanks; ++q)
    n_cand += s.counts[q];
  const int want = min(n_cand, kTopK);
  const auto visit_cand = [&](auto f) {
#pragma unroll
    for (int i = 0; i < kPerLane; ++i)
      f(cand[i]);
  };
  uint64_t t = want > 0 ? coarse_select<kThreads, kMergeList>(visit_cand, want, cs, s) : uint64_t{0};
  int kept = 0;
#pragma unroll
  for (int i = 0; i < kPerLane; ++i)
    kept += __popc(__ballot_sync(0xffffffff, cand[i] != 0 && cand[i] >= t));
  if (lane == 0) s.wkept[warp] = kept;
  __syncthreads();

  // ---- certificate (dcp_topk_merge.cuh's) ----
  const int L = p.global_lens[row];
  unsigned fail = 0;
#pragma unroll
  for (int q = 0; q < kNumRanks; ++q) {
    const int sq = s.counts[q];
    int kq = 0;
#pragma unroll
    for (int w = 0; w < kWPR; ++w)
      kq += s.wkept[q * kWPR + w];
    const int local_len = max((L - q + kNumRanks - 1) / kNumRanks, 0);
    if (want > 0 && kq == sq && local_len > sq) fail |= 1u << q;
  }
  const bool own_failed = (fail >> p.rank) & 1;

  if (fail) {
    // ---- rescue: the failed ranks' full local top-kTopK ----
    device::PDLWaitPrimary<true>();  // the logits (and the local kernel) are complete
    if (own_failed) {
      // this rank's own local top-kTopK, tagged, into its rescue slot
      const int n = max(min(p.local_lens[row], p.width), 0);
      const float* const score = p.logits + static_cast<int64_t>(row) * p.logits_stride;
      RowKeys<kThreads, 0> keys;
      keys.load(score, n);
      const uint64_t t_own = n > kTopK ? select_kth([&](auto f) { keys.visit(f); }, kTopK, s) : uint64_t{0};
      uint64_t* const own = p.buffer + rescue_base;
      const int written = compact_selected<kThreads>(
          keys,
          t_own,
          [&](int e, int l, float x) {
            device::ptx::store_relaxed_sys(own + e, pack_entry(__float_as_int(x), l * kNumRanks + p.rank, tag));
          },
          s);
      for (int e = written + tid; e < kTopK; e += kThreads)
        device::ptx::store_relaxed_sys(own + e, pack_entry(0, -1, tag));
      __syncthreads();
    }
    uint64_t* const keys = p.union_scratch + static_cast<int64_t>(row) * kNumRanks * kTopK;
#pragma unroll 1
    for (int q = 0; q < kNumRanks; ++q) {
      if (fail >> q & 1) {
        const auto* src = reinterpret_cast<const uint64_t*>(p.peer_ptrs[q]) + rescue_base;
        uint64_t tmp[kPerThread];
        poll_tagged<kPerThread>(src + tid, kThreads, tag, p.deadline_ns, tmp);
#pragma unroll
        for (int i = 0; i < kPerThread; ++i)
          keys[q * kTopK + tid + i * kThreads] = entry_key(tmp[i]);
      } else if (q_of == q) {
#pragma unroll
        for (int i = 0; i < kPerLane; ++i)
          keys[q * kTopK + sub * 32 + lane + i * 32 * kWPR] = cand[i];
        for (int e = kCandCap + sub * 32 + lane; e < kTopK; e += 32 * kWPR)
          keys[q * kTopK + e] = 0;
      }
    }
    __syncthreads();
    const auto visit_union = [&](auto f) {
#pragma unroll 4
      for (int e = tid; e < kNumRanks * kTopK; e += kThreads)
        f(keys[e]);
    };
    int mine = 0, n_union;
    visit_union([&](uint64_t k) { mine += k != 0; });
    block_exclusive_sum<kWarps>(mine, n_union, s);
    t = select_kth(visit_union, min(n_union, kTopK), s);
  }

  // ---- this rank's keys >= t* -> widened slots + local KV rows ----
  int32_t* const out_slots = p.out_slots + static_cast<int64_t>(row) * kTopK;
  int32_t* const out_local = p.out_local + static_cast<int64_t>(row) * kTopK;
  const auto emit = [&](int e, uint64_t k) {
    const int pos = static_cast<int>(~static_cast<uint32_t>(k));  // global position
    const int l = pos / kNumRanks;                                // this rank's local position
    const int page = pt_cached ? s_pt[l / p.page_size] : pt[l / p.page_size];
    out_slots[e] = page * p.span + pos % p.span;
    out_local[e] = page * p.page_size + l % p.page_size;
  };
  int count;
  if (!own_failed) {
    // every own key >= t* was sent (some sent key is below t*, or all were
    // sent): this rank's warps hold them; slots in thread order
    int mine = 0;
    if (q_of == p.rank) {
#pragma unroll
      for (int i = 0; i < kPerLane; ++i)
        mine += t != 0 && cand[i] != 0 && cand[i] >= t;
    }
    int at = block_exclusive_sum<kWarps>(mine, count, s);
    if (q_of == p.rank) {
#pragma unroll
      for (int i = 0; i < kPerLane; ++i)
        if (t != 0 && cand[i] != 0 && cand[i] >= t) emit(at++, cand[i]);
    }
  } else {
    // own keys >= t* are in this rank's rescue slot (written above, this CTA)
    const uint64_t* const own = p.buffer + rescue_base;
    uint64_t mk[kPerThread];
    int mine = 0;
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
      mk[i] = entry_key(device::ptx::load_relaxed_sys(own + tid + i * kThreads));
      mine += t != 0 && mk[i] != 0 && mk[i] >= t;
    }
    int at = block_exclusive_sum<kWarps>(mine, count, s);
#pragma unroll
    for (int i = 0; i < kPerThread; ++i)
      if (t != 0 && mk[i] != 0 && mk[i] >= t) emit(at++, mk[i]);
  }
  for (int e = count + tid; e < kTopK; e += kThreads) {
    out_slots[e] = -1;
    out_local[e] = -1;
  }
  if (tid == 0) {
    p.out_lens[row] = count;
    p.fallback[row] = fail != 0;
  }
  // Complete only after the local kernel: its CTAs of other rows may still be
  // pushing, and the kernels after this one wait for this grid alone.
  device::PDLWaitPrimary<true>();
  __syncthreads();
  if (tid == 0) p.counters[row] = c + 1;
}

}  // namespace dcp_topk_exchange

template <int64_t kNumRanks, int64_t kTopK, int64_t kCandK>
struct DcpTopKExchangeKernel {
  static constexpr int kLocalThreads = 1024;
  static constexpr int kLocalCache = 16;   // local positions held in registers: 16K
  static constexpr int kCandCap = kCandK;  // candidates a rank sends per row (its top-kCandK)
  static constexpr auto local_kernel =
      dcp_topk_exchange::local_topk_push_kernel<kNumRanks, kCandK, kCandCap, kLocalThreads, kLocalCache>;
  static constexpr int kMergeThreads = 1024;
  static constexpr auto merge_kernel =
      dcp_topk_exchange::exchange_merge_kernel<kNumRanks, kTopK, kCandCap, kMergeThreads>;

  /**
   * \brief This rank's local top-kCandK of every row, multicast into every
   * rank's candidate slot (PDL launch).
   */
  static void local_push(
      tvm::ffi::TensorView logits,
      tvm::ffi::TensorView local_lens,
      tvm::ffi::TensorView counters,
      int64_t mc_buffer,
      int64_t rank,
      int64_t max_rows) {
    using namespace host;
    auto R = SymbolicSize{"rows"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({R, -1}).with_strides({-1, 1}).with_dtype<float>().with_device(device_).verify(logits);
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device_).verify(local_lens);
    TensorMatcher({-1}).with_dtype<int64_t>().with_device(device_).verify(counters);
    const auto rows = static_cast<int32_t>(R.unwrap());
    RuntimeCheck(rows <= max_rows && counters.size(0) >= max_rows, "dcp_topk_exchange: rows ", rows, " > max_rows");
    if (rows == 0) return;
    const auto params = dcp_topk_exchange::LocalParams{
        .logits = static_cast<const float*>(logits.data_ptr()),
        .logits_stride = logits.stride(0),
        .width = static_cast<int32_t>(logits.size(1)),
        .local_lens = static_cast<const int32_t*>(local_lens.data_ptr()),
        .counters = static_cast<const int64_t*>(counters.data_ptr()),
        .mc_buffer = reinterpret_cast<uint64_t*>(mc_buffer),
        .rank = static_cast<int32_t>(rank),
        .max_rows = static_cast<int32_t>(max_rows),
    };
    LaunchKernel(rows, kLocalThreads, device_.unwrap()).enable_pdl(true)(local_kernel, params);
  }

  /**
   * \brief The exact merge of every row (PDL launch, right after local_push on
   * the same stream); see dcp_topk_exchange.py for the tensor contract.
   */
  static void merge(
      tvm::ffi::TensorView buffer,
      tvm::ffi::TensorView peer_ptrs,
      tvm::ffi::TensorView counters,
      tvm::ffi::TensorView global_lens,
      tvm::ffi::TensorView local_lens,
      tvm::ffi::TensorView logits,
      tvm::ffi::TensorView page_table,
      tvm::ffi::TensorView out_slots,
      tvm::ffi::TensorView out_local,
      tvm::ffi::TensorView out_lens,
      tvm::ffi::TensorView out_fallback,
      tvm::ffi::TensorView union_scratch,
      int64_t rank,
      int64_t span,
      int64_t page_size,
      int64_t max_rows,
      int64_t rows_per_table_row,
      int64_t deadline_ns) {
    using namespace host;
    auto R = SymbolicSize{"rows"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({-1}).with_dtype<int64_t>().with_device(device_).verify(buffer);
    TensorMatcher({kNumRanks}).with_dtype<int64_t>().with_device(device_).verify(peer_ptrs);
    TensorMatcher({-1}).with_dtype<int64_t>().with_device(device_).verify(counters);
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device_).verify(global_lens);
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device_).verify(local_lens);
    TensorMatcher({R, -1}).with_strides({-1, 1}).with_dtype<float>().with_device(device_).verify(logits);
    TensorMatcher({-1, -1}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(device_).verify(page_table);
    TensorMatcher({R, kTopK}).with_strides({kTopK, 1}).with_dtype<int32_t>().with_device(device_).verify(out_slots);
    TensorMatcher({R, kTopK}).with_strides({kTopK, 1}).with_dtype<int32_t>().with_device(device_).verify(out_local);
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device_).verify(out_lens);
    TensorMatcher({R}).with_dtype<int32_t>().with_device(device_).verify(out_fallback);
    TensorMatcher({-1, kNumRanks * kTopK}).with_dtype<int64_t>().with_device(device_).verify(union_scratch);
    const auto rows = static_cast<int32_t>(R.unwrap());
    RuntimeCheck(rows <= max_rows && counters.size(0) >= max_rows, "dcp_topk_exchange: rows ", rows, " > max_rows");
    RuntimeCheck(union_scratch.size(0) >= rows, "dcp_topk_exchange: union_scratch rows < ", rows);
    RuntimeCheck(rows_per_table_row >= 1, "dcp_topk_exchange: rows_per_table_row < 1");
    RuntimeCheck(
        page_table.size(0) * rows_per_table_row >= rows,
        "dcp_topk_exchange: page_table rows x rows_per_table_row < ",
        rows);
    const int64_t need = 2LL * max_rows * (kNumRanks * (kCandCap + 2) + kTopK);
    RuntimeCheck(buffer.size(0) >= need, "dcp_topk_exchange: buffer numel ", buffer.size(0), " < ", need);
    const int64_t max_pos = page_table.size(1) * span;
    RuntimeCheck(
        max_pos <= dcp_topk_exchange::kEmptyPos, "dcp_topk_exchange: positions up to ", max_pos, " exceed 24 bits");
    RuntimeCheck(span == page_size * kNumRanks, "dcp_topk_exchange: span != page_size * ranks");
    RuntimeCheck(deadline_ns > 0, "dcp_topk_exchange: the peer-wait deadline must be positive");
    if (rows == 0) return;
    const auto params = dcp_topk_exchange::MergeParams{
        .buffer = static_cast<uint64_t*>(buffer.data_ptr()),
        .peer_ptrs = static_cast<const int64_t*>(peer_ptrs.data_ptr()),
        .counters = static_cast<int64_t*>(counters.data_ptr()),
        .global_lens = static_cast<const int32_t*>(global_lens.data_ptr()),
        .local_lens = static_cast<const int32_t*>(local_lens.data_ptr()),
        .logits = static_cast<const float*>(logits.data_ptr()),
        .logits_stride = logits.stride(0),
        .width = static_cast<int32_t>(logits.size(1)),
        .page_table = static_cast<const int32_t*>(page_table.data_ptr()),
        .page_table_stride = page_table.stride(0),
        .rows_per_table_row = static_cast<int32_t>(rows_per_table_row),
        .out_slots = static_cast<int32_t*>(out_slots.data_ptr()),
        .out_local = static_cast<int32_t*>(out_local.data_ptr()),
        .out_lens = static_cast<int32_t*>(out_lens.data_ptr()),
        .fallback = static_cast<int32_t*>(out_fallback.data_ptr()),
        .union_scratch = static_cast<uint64_t*>(union_scratch.data_ptr()),
        .rank = static_cast<int32_t>(rank),
        .span = static_cast<int32_t>(span),
        .page_size = static_cast<int32_t>(page_size),
        .max_rows = static_cast<int32_t>(max_rows),
        .deadline_ns = deadline_ns,
    };
    LaunchKernel(rows, kMergeThreads, device_.unwrap()).enable_pdl(true)(merge_kernel, params);
  }
};

}  // namespace sglang
'''
