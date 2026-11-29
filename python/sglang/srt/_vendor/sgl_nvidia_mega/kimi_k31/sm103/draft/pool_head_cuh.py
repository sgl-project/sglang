# SPDX-License-Identifier: Apache-2.0
"""``pool_head.cuh`` of sgl-nvidia-mega 10a574c (sgl_nvidia_mega/kimi_k31/sm103/draft/pool_head.cuh), verbatim, as a
Python string: SGLang's Python source overlay carries only .py files, so the JIT header ships as text and
``_cuh.materialize`` writes it, content-addressed, under SGLang's JIT cache before ``load_jit`` compiles it.
Vendored in ARIA R4-MV's layout (tasks 4dcca787, fc69eb7c); see ``sglang.srt._vendor.sgl_nvidia_mega``."""

NAME = "pool_head.cuh"
SHA256 = "d065ea0da9ba9d6f630db7e80eec296e82b72d7a4ef8a2191bb26feadd2b6d89"

SOURCE = r'''// SPDX-License-Identifier: Apache-2.0
// K3.1 DFlash2 corrector head: a draft block's candidate pool in one launch.
//
// Replaces pool_select.py's two ClusterSelect launches and the multimem all-gather between them
// (triton_symm_mem_ag: an entry barrier, the stores, an exit barrier; three dependent launches without PDL)
// with one PDL launch of one 8-CTA cluster per request:
//
//   1. rank select: the top K of this rank's vocab shard, by the max over the draft slots of the shard
//      logits (ClusterSelect "rank");
//   2. publish: the taken candidates' slot logits and global ids, in index order (the row ClusterSelect
//      "rank" writes), staged across the cluster by position and multicast in 16-byte stores into every
//      rank's exchange row;
//   3. pool select: the top POOL of the world x K gathered candidates (ClusterSelect "pool") into the
//      pool's base logits [S, POOL] and ids [POOL].
//
// Numerics (declared): bitwise ClusterSelect's. Both selections use its 16-bit order keys of the BF16
// maxima over the slots (-0 below +0), its threshold (two 8-bit radix rounds over the cluster's
// histograms), its tie rule (of the keys at the threshold, the lowest indices) and its index-order
// compaction, so the published rows, the pool's base logits and its ids are ClusterSelect's bit for bit.
// What differs is where the counts come from: each CTA's counts above and at the threshold are read from
// the exchanged histograms instead of a third exchange.
//
// Exchange (Lamport): the rows are uint32 words, [2 parities][max_bs][world][(S + 2) K / 2], that read
// kEmpty until written. A reader polls its words until none is kEmpty, then writes them kEmpty again. A
// per-request call counter (epoch, bumped by the call) picks the parity, so a row is rewritten two calls
// later, after every rank has read it (each rank publishes call n + 1 only after its call n). One
// exception to bitwise: a published word whose two BF16 logits are both 0xFFFF (a NaN) would read as
// empty; it is published as two 0x7FFF NaNs. A peer that has not published within deadline_ns faults.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>

#ifndef K31_POOL_HEAD_NS
#define K31_POOL_HEAD_NS k31_pool_head
#endif

namespace K31_POOL_HEAD_NS {

constexpr int kCtas = 8;                // the cluster: one per request
constexpr int kMaxThreads = 512;
constexpr int kMaxWarps = kMaxThreads / 32;
constexpr int kMaxSlots = 15;           // draft slots (block - 1)
constexpr int kMaxOwn = 512;            // pool positions a CTA stages and publishes (K / 8)
constexpr uint32_t kEmpty = 0xFFFFFFFFu;
constexpr uint32_t kNaNPair = 0x7FFF7FFFu;
constexpr int kProfSlots = 32;

struct Params {
  const uint16_t* logits;  // BF16 bits [bs * block, ld]; slot s of request b is row b * block + 1 + s
  int64_t ld;
  int block;
  int shard;        // columns of a logits row (the padded vocab shard)
  int num_org;      // valid columns
  int vocab_start;  // global id of column 0
  int k;            // candidates per rank (published)
  int pool;         // candidates selected from the gathered world * k
  int world;
  int rank;
  int max_bs;
  int64_t row_words;  // (S + 2) * k / 2
  uint32_t* mc;       // multicast address of the exchange buffer
  uint32_t* xbuf;     // this rank's exchange buffer
  uint32_t* epoch;    // [max_bs] call counters
  uint16_t* base;     // [bs, S, pool] BF16 bits
  int64_t* cand;      // [bs, pool]
  int64_t deadline_ns;
  unsigned long long* prof;  // globaltimer at phase ends (cluster 0, CTA 0, thread 0) or null
};

struct Smem {
  int hist[2][256];
  int allh[2][kCtas][256];  // [round][CTA][bin], pushed by every CTA of the cluster
  int warp_sum[kMaxWarps];
  int block_total;
  int found[2][2];          // [round] (bin, count above it)
  int counts[kCtas][2];     // per CTA: (above, at) the threshold
  alignas(16) uint16_t stage_logit[kMaxSlots][kMaxOwn];
  alignas(16) uint32_t stage_id[kMaxOwn];
};

// ---- PTX helpers

__device__ __forceinline__ int64_t globaltimer_();

__device__ __forceinline__ uint32_t cluster_ctarank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

__device__ __forceinline__ void cluster_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}

__device__ __forceinline__ void cluster_arrive() {
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
}

__device__ __forceinline__ void cluster_wait() {
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

__device__ __forceinline__ void cluster_sync() {
  cluster_arrive();
  cluster_wait();
}

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void st_peer_u32(const void* local, uint32_t value, uint32_t peer) {
  asm volatile(
      "{ .reg .b32 d; mapa.shared::cluster.u32 d, %0, %2; st.shared::cluster.u32 [d], %1; }" ::"r"(smem_addr(local)),
      "r"(value),
      "r"(peer)
      : "memory");
}

__device__ __forceinline__ void st_peer_u16(const void* local, uint16_t value, uint32_t peer) {
  asm volatile(
      "{ .reg .b32 d; mapa.shared::cluster.u32 d, %0, %2; st.shared::cluster.u16 [d], %1; }" ::"r"(smem_addr(local)),
      "h"(value),
      "r"(peer)
      : "memory");
}

__device__ __forceinline__ uint4 ld_global_16(const void* p) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ uint4 ld_relaxed_sys_16(const void* p) {
  uint4 v;
  asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ void st_global_16(void* p, uint4 v) {
  asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ void multimem_st_16(void* mc, uint4 v) {
  // v4 multimem.st takes .f32 (stored as raw bits), not .b32.
  asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(mc),
               "f"(__uint_as_float(v.x)),
               "f"(__uint_as_float(v.y)),
               "f"(__uint_as_float(v.z)),
               "f"(__uint_as_float(v.w))
               : "memory");
}

__device__ __forceinline__ int64_t globaltimer_() {
  int64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ int64_t globaltimer() {
  int64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ void pdl_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ void pdl_trigger() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// FP32 of the BF16 in half `e & 1` of word `w`.
__device__ __forceinline__ float bf16_at(uint32_t w, int e) {
  return __uint_as_float((e & 1) ? (w & 0xFFFF0000u) : (w << 16));
}

__device__ __forceinline__ uint16_t bits_at(uint32_t w, int e) {
  return static_cast<uint16_t>((e & 1) ? (w >> 16) : (w & 0xFFFFu));
}

__device__ __forceinline__ uint32_t word_of(const uint4& v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

// pool_select.key16: the unsigned order key of a BF16 value (given exactly as FP32).
__device__ __forceinline__ int key16(float value) {
  const int bits = static_cast<int>((__float_as_uint(value) >> 16) & 0xFFFFu);
  return (bits & 0x8000) ? 0xFFFF - bits : (bits | 0x8000);
}

// Exclusive prefix over the block's threads in order, and the block total. Two barriers.
__device__ __forceinline__ int block_scan(int value, int& total, Smem& s) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
  int scan = value;
#pragma unroll
  for (int shift = 1; shift < 32; shift <<= 1) {
    const int other = __shfl_up_sync(0xFFFFFFFFu, scan, shift);
    if (lane >= shift) scan += other;
  }
  if (lane == 31) s.warp_sum[warp] = scan;
  __syncthreads();
  int before = scan - value, sum = 0;
  for (int w = 0; w < warps; ++w) {
    const int x = s.warp_sum[w];
    if (w < warp) before += x;
    sum += x;
  }
  __syncthreads();
  total = sum;
  return before;
}

// Adds `hit` lanes' digits into hist, one shared atomic per distinct digit of the warp (the top keys of a
// row share their high bytes; per-key atomics on one bin serialize).
__device__ __forceinline__ void hist_add(int* hist, bool hit, int digit) {
  const int lane = threadIdx.x & 31;
  const unsigned same = __match_any_sync(0xFFFFFFFFu, hit ? digit : 0x10000 + lane);
  if (hit && lane == __ffs(same) - 1) atomicAdd(&hist[digit], __popc(same));
}

// Pushes this CTA's round-r histogram into every CTA's allh[r][c]; the caller syncs the cluster.
__device__ __forceinline__ void push_hist(Smem& s, int r, uint32_t c) {
  for (int i = threadIdx.x; i < 256; i += blockDim.x) {
    const int v = s.hist[r][i];
#pragma unroll
    for (uint32_t p = 0; p < kCtas; ++p) st_peer_u32(&s.allh[r][c][i], static_cast<uint32_t>(v), p);
  }
}

// ClusterSelect.threshold over the cluster's round-r histograms: the bin holding the need-th largest key
// and the count above it, into s.found[r] (every CTA finds the same).
__device__ __forceinline__ void threshold(Smem& s, int r, int need) {
  const int t = threadIdx.x;
  const int b = 255 - t;  // thread t scans bins from the top
  int total = 0;
  if (t < 256) {
#pragma unroll
    for (int p = 0; p < kCtas; ++p) total += s.allh[r][p][b];
  }
  int sum;
  const int before = block_scan(total, sum, s);
  if (t < 256 && before < need && before + total >= need) {
    s.found[r][0] = b;
    s.found[r][1] = before;
  }
  __syncthreads();
}

// Every CTA's counts above and at the threshold (hb, lb), from the exchanged histograms: warp p sums CTA
// p's bins above hb (round 1) and above lb (round 2).
__device__ __forceinline__ void cta_counts(Smem& s, int hb, int lb) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (warp < kCtas) {
    int gt = 0;
    for (int i = lane; i < 256; i += 32) {
      if (i > hb) gt += s.allh[0][warp][i];
      if (i > lb) gt += s.allh[1][warp][i];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) gt += __shfl_xor_sync(0xFFFFFFFFu, gt, o);
    if (lane == 0) {
      s.counts[warp][0] = gt;
      s.counts[warp][1] = s.allh[1][warp][lb];
    }
  }
  __syncthreads();
}

// The radix select of `top` keys (8 per thread, -1 absent) over the cluster. Returns this thread's first
// output position (index order) and sets thr / quota for take(): a key k is taken iff k > thr, or k == thr
// and its rank among this CTA's keys at thr (in index order) is below quota.
__device__ __forceinline__ void prof_mark(const Params& p, int slot) {
  if (p.prof != nullptr && blockIdx.y == 0 && blockIdx.x == 0 && threadIdx.x == 0)
    p.prof[slot] = static_cast<unsigned long long>(globaltimer_());
}

struct Selection {
  int thr;
  int quota;
  int pos;      // this thread's first output position
  int rank_eq;  // this thread's first rank among the CTA's keys at thr
  int first;    // the CTA's first output position
  int count;    // the CTA's output positions (below top)
};

__device__ __forceinline__ Selection select_top(const Params& prm, int ps, Smem& s, const int (&keys)[8], int top, uint32_t c) {
  // round 1: high bytes
#pragma unroll
  for (int e = 0; e < 8; ++e) hist_add(s.hist[0], keys[e] >= 0, keys[e] >> 8);
  __syncthreads();
  prof_mark(prm, ps + 0);
  push_hist(s, 0, c);
  cluster_sync();
  prof_mark(prm, ps + 1);
  threshold(s, 0, top);
  prof_mark(prm, ps + 2);
  const int hb = s.found[0][0], above_b = s.found[0][1];
  // round 2: low bytes inside the threshold's high byte
#pragma unroll
  for (int e = 0; e < 8; ++e)
    if (keys[e] >= 0 && (keys[e] >> 8) == hb) atomicAdd(&s.hist[1][keys[e] & 255], 1);  // spread digits
  __syncthreads();
  prof_mark(prm, ps + 3);
  push_hist(s, 1, c);
  cluster_sync();
  prof_mark(prm, ps + 4);
  threshold(s, 1, top - above_b);
  const int lb = s.found[1][0], above_l = s.found[1][1];
  cta_counts(s, hb, lb);
  prof_mark(prm, ps + 5);
  Selection sel;
  sel.thr = hb * 256 + lb;
  const int take_eq = top - above_b - above_l;
  int eq_prev = 0, sel_prev = 0;
  for (int p = 0; p < static_cast<int>(c); ++p) {
    const int taken = min(max(take_eq - eq_prev, 0), s.counts[p][1]);
    sel_prev += s.counts[p][0] + taken;
    eq_prev += s.counts[p][1];
  }
  sel.quota = take_eq - eq_prev;
  sel.first = sel_prev;
  sel.count = min(s.counts[c][0] + min(max(sel.quota, 0), s.counts[c][1]), max(top - sel_prev, 0));
  int gt = 0, eq = 0;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    gt += keys[e] > sel.thr;
    eq += keys[e] == sel.thr;
  }
  int sum;
  const int before = block_scan((gt << 16) | eq, sum, s);
  const int gt_before = before >> 16, eq_before = before & 0xFFFF;
  sel.rank_eq = eq_before;
  sel.pos = sel_prev + gt_before + min(eq_before, max(sel.quota, 0));
  return sel;
}

template <int S>
__global__ void __launch_bounds__(kMaxThreads, 1) pool_head_kernel(const Params p) {
  __shared__ Smem s;
  // This CTA's taken candidates in output order before they are copied out lane-contiguously:
  // slot logits [S][cap] BF16, then ids [cap] (cap = max(k, pool) rounded up to 8).
  extern __shared__ __align__(16) uint8_t dynamic_smem[];
  const int cap = (max(p.k, p.pool) + 7) / 8 * 8;
  uint16_t* loc_logit = reinterpret_cast<uint16_t*>(dynamic_smem);
  uint32_t* loc_id = reinterpret_cast<uint32_t*>(dynamic_smem + static_cast<size_t>(S) * cap * 2);
  const uint32_t c = cluster_ctarank();
  const int b = blockIdx.y;
  const int tid = threadIdx.x;
  const int K = p.k;
  // A peer's shared memory may be written only once the peer has started: arrive here, wait before the
  // first DSMEM store.
  cluster_arrive_relaxed();
  prof_mark(p, 0);
  for (int i = tid; i < 2 * 256; i += blockDim.x) s.hist[i >> 8][i & 255] = 0;
  // Written only by this kernel's earlier launches.
  const uint32_t epoch = *reinterpret_cast<volatile uint32_t*>(p.epoch + b);
  const int64_t slot_words = static_cast<int64_t>(p.world) * p.row_words;
  const int64_t parity_base = (static_cast<int64_t>(epoch & 1) * p.max_bs + b) * slot_words;
  pdl_wait();
  pdl_trigger();
  prof_mark(p, 1);

  // ---- 1. rank select: thread t owns columns c * shard / 8 + 8 t .. + 8
  const int n1 = p.shard / (8 * kCtas);
  const int j0 = static_cast<int>(c) * (p.shard / kCtas) + 8 * tid;
  uint4 vals[S];
  int keys[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) keys[e] = -1;
  if (tid < n1) {
    const uint16_t* row = p.logits + (static_cast<int64_t>(b) * p.block + 1) * p.ld + j0;
#pragma unroll
    for (int sl = 0; sl < S; ++sl) vals[sl] = ld_global_16(row + sl * p.ld);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      float best = bf16_at(word_of(vals[0], e >> 1), e);
#pragma unroll
      for (int sl = 1; sl < S; ++sl) best = fmaxf(best, bf16_at(word_of(vals[sl], e >> 1), e));
      if (j0 + e < p.num_org) keys[e] = key16(best);
    }
  }
  __syncthreads();  // the histograms are zeroed
  cluster_wait();   // every peer has started
  prof_mark(p, 2);
  {
    const Selection sel = select_top(p, 16, s, keys, K, c);
    prof_mark(p, 3);
    // the taken candidates in output order, locally; then each to the CTA that publishes its position
    // (CTA o: positions [o own, (o + 1) own)), lane-contiguous
    int pos = sel.pos, rank_eq = sel.rank_eq;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const bool take = keys[e] > sel.thr || (keys[e] == sel.thr && rank_eq < sel.quota);
      if (keys[e] == sel.thr) ++rank_eq;
      if (take && pos < K) {
        const int i = pos - sel.first;
#pragma unroll
        for (int sl = 0; sl < S; ++sl) loc_logit[sl * cap + i] = bits_at(word_of(vals[sl], e >> 1), e);
        loc_id[i] = static_cast<uint32_t>(j0 + e + p.vocab_start);
        ++pos;
      }
    }
    __syncthreads();
    const int own = K / kCtas;
    for (int i = tid; i < sel.count; i += blockDim.x) {
      const int g = sel.first + i;
      const uint32_t owner = static_cast<uint32_t>(g / own);
      const int o = g % own;
#pragma unroll
      for (int sl = 0; sl < S; ++sl) st_peer_u16(&s.stage_logit[sl][o], loc_logit[sl * cap + i], owner);
      st_peer_u32(&s.stage_id[o], loc_id[i], owner);
    }
  }
  cluster_sync();  // the staged slices are complete
  prof_mark(p, 4);
  {
    // publish this CTA's slice of the row: slot s's logits at words (s K + c own) / 2, ids at S K / 2 + c own
    const int own = K / kCtas;
    const int logit_vecs = own / 8;  // 16-byte vectors per slot
    const int nvec = S * logit_vecs + own / 4;
    uint32_t* dst = p.mc + parity_base + static_cast<int64_t>(p.rank) * p.row_words;
    for (int v = tid; v < nvec; v += blockDim.x) {
      uint4 w;
      int64_t word;
      if (v < S * logit_vecs) {
        const int sl = v / logit_vecs, q = v % logit_vecs;
        w = *reinterpret_cast<const uint4*>(&s.stage_logit[sl][q * 8]);
        w.x = w.x == kEmpty ? kNaNPair : w.x;
        w.y = w.y == kEmpty ? kNaNPair : w.y;
        w.z = w.z == kEmpty ? kNaNPair : w.z;
        w.w = w.w == kEmpty ? kNaNPair : w.w;
        word = (static_cast<int64_t>(sl) * K + static_cast<int64_t>(c) * own) / 2 + q * 4;
      } else {
        const int q = v - S * logit_vecs;
        w = *reinterpret_cast<const uint4*>(&s.stage_id[q * 4]);
        word = static_cast<int64_t>(S) * K / 2 + static_cast<int64_t>(c) * own + q * 4;
      }
      multimem_st_16(dst + word, w);
    }
  }
  prof_mark(p, 5);

  // ---- 3. pool select: thread t owns gathered candidates c * world K / 8 + 8 t .. + 8 (rank w = j / K)
  const int chunk2 = p.world * K / kCtas;
  const int n2 = chunk2 / 8;
  const int g0 = static_cast<int>(c) * chunk2 + 8 * tid;
  const int w_src = g0 / K, p0 = g0 % K;
  uint32_t* src = p.xbuf + parity_base + static_cast<int64_t>(w_src) * p.row_words;
  uint4 gv[S];
  uint4 ids[2];
#pragma unroll
  for (int e = 0; e < 8; ++e) keys[e] = -1;
  for (int i = tid; i < 2 * 256; i += blockDim.x) s.hist[i >> 8][i & 255] = 0;
  if (tid < n2) {
    // Lamport poll of this thread's S + 2 vectors
    unsigned pending = (1u << (S + 2)) - 1;
    int64_t start = 0;
    while (true) {
#pragma unroll
      for (int sl = 0; sl < S + 2; ++sl) {
        if (pending >> sl & 1) {
          const int64_t word = sl < S ? (static_cast<int64_t>(sl) * K + p0) / 2
                                      : static_cast<int64_t>(S) * K / 2 + p0 + (sl - S) * 4;
          const uint4 v = ld_relaxed_sys_16(src + word);
          if (sl < S) {
            gv[sl] = v;
          } else {
            ids[sl - S] = v;
          }
          if (v.x != kEmpty && v.y != kEmpty && v.z != kEmpty && v.w != kEmpty) pending &= ~(1u << sl);
        }
      }
      if (!pending) break;
      if (start == 0) {
        start = globaltimer();
      } else if (globaltimer() - start > p.deadline_ns) {
        printf("k31 pool head: rank %d never published (request %d, CTA %d, thread %d)\n", w_src, b, static_cast<int>(c), tid);
        __trap();
      }
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      float best = bf16_at(word_of(gv[0], e >> 1), e);
#pragma unroll
      for (int sl = 1; sl < S; ++sl) best = fmaxf(best, bf16_at(word_of(gv[sl], e >> 1), e));
      keys[e] = key16(best);
    }
    // read: empty again for the call that reuses this parity
    const uint4 empty = make_uint4(kEmpty, kEmpty, kEmpty, kEmpty);
#pragma unroll
    for (int sl = 0; sl < S + 2; ++sl) {
      const int64_t word = sl < S ? (static_cast<int64_t>(sl) * K + p0) / 2
                                  : static_cast<int64_t>(S) * K / 2 + p0 + (sl - S) * 4;
      st_global_16(src + word, empty);
    }
  }
  __syncthreads();  // the histograms are zeroed
  prof_mark(p, 6);
  {
    const Selection sel = select_top(p, 24, s, keys, p.pool, c);
    if (c == 0 && tid == 0) p.epoch[b] = epoch + 1;  // every CTA read it before the cluster syncs above
    prof_mark(p, 7);
    int pos = sel.pos, rank_eq = sel.rank_eq;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const bool take = keys[e] > sel.thr || (keys[e] == sel.thr && rank_eq < sel.quota);
      if (keys[e] == sel.thr) ++rank_eq;
      if (take && pos < p.pool) {
        const int i = pos - sel.first;
#pragma unroll
        for (int sl = 0; sl < S; ++sl) loc_logit[sl * cap + i] = bits_at(word_of(gv[sl], e >> 1), e);
        loc_id[i] = word_of(ids[e >> 2], e & 3);
        ++pos;
      }
    }
    __syncthreads();
    // this CTA's output positions [first, first + count), lane-contiguous
    uint16_t* base = p.base + static_cast<int64_t>(b) * S * p.pool + sel.first;
    int64_t* cand = p.cand + static_cast<int64_t>(b) * p.pool + sel.first;
    for (int i = tid; i < sel.count; i += blockDim.x) {
#pragma unroll
      for (int sl = 0; sl < S; ++sl) base[static_cast<int64_t>(sl) * p.pool + i] = loc_logit[sl * cap + i];
      cand[i] = static_cast<int64_t>(static_cast<int32_t>(loc_id[i]));
    }
  }
  prof_mark(p, 8);
  // No CTA may exit while a peer can still write its shared memory (the last DSMEM stores are the
  // histogram pushes, synced inside select_top).
}

inline bool is_type(const tvm::ffi::TensorView& t, DLDataTypeCode code, int bits) {
  return t.dtype().code == code && t.dtype().bits == bits && t.dtype().lanes == 1;
}

struct Binding {
  // logits [rows, shard] BF16 (rows = bs * block); xbuf [2 * max_bs * world * row_words] int32 (symmetric,
  // initialized to -1); epoch [max_bs] int32 (zeroed once); base [>= bs, S, pool] BF16; cand [>= bs, pool]
  // int64; prof [>= 16] int64 or empty.
  static void run(const tvm::ffi::TensorView logits, const int64_t block, const tvm::ffi::TensorView xbuf,
                  const int64_t mc, const tvm::ffi::TensorView epoch, const tvm::ffi::TensorView base,
                  const tvm::ffi::TensorView cand, const int64_t num_org, const int64_t vocab_start, const int64_t k,
                  const int64_t pool, const int64_t world, const int64_t rank, const int64_t max_bs,
                  const int64_t deadline_ns, const tvm::ffi::TensorView prof) {
    using namespace sglang::host;
    RuntimeCheck(is_type(logits, kDLBfloat, 16) && logits.dim() == 2 && logits.stride(1) == 1, "logits [rows, shard] BF16");
    const int64_t rows = logits.size(0), shard = logits.size(1), ld = logits.stride(0);
    RuntimeCheck(block >= 2 && block - 1 <= kMaxSlots && rows % block == 0, "rows = bs * block, block 2..16");
    const int64_t bs = rows / block, S = block - 1;
    RuntimeCheck(bs >= 1 && bs <= max_bs, "1 <= bs <= max_bs");
    RuntimeCheck(shard % (8 * kCtas) == 0 && ld % 8 == 0 && reinterpret_cast<uintptr_t>(logits.data_ptr()) % 16 == 0,
                 "16-byte aligned logits rows of 64-column multiples");
    RuntimeCheck(k % (8 * kCtas) == 0 && k / kCtas <= kMaxOwn && (world * k) % (8 * kCtas) == 0, "k: 8 x 8 x n, <= 4096");
    RuntimeCheck(num_org >= k && num_org <= shard, "a shard holds k valid columns");
    RuntimeCheck(pool >= 1 && pool <= world * k, "pool <= world * k");
    const int64_t row_words = (S + 2) * k / 2;
    RuntimeCheck(is_type(xbuf, kDLInt, 32) && xbuf.numel() >= 2 * max_bs * world * row_words, "xbuf words");
    RuntimeCheck(is_type(epoch, kDLInt, 32) && epoch.numel() >= max_bs, "epoch [max_bs] int32");
    RuntimeCheck(is_type(base, kDLBfloat, 16) && base.dim() == 3 && base.size(0) >= bs && base.size(1) == S &&
                     base.size(2) == pool && base.is_contiguous(),
                 "base [bs, S, pool] BF16 contiguous");
    RuntimeCheck(is_type(cand, kDLInt, 64) && cand.dim() == 2 && cand.size(0) >= bs && cand.size(1) == pool &&
                     cand.is_contiguous(),
                 "cand [bs, pool] int64 contiguous");
    RuntimeCheck(mc != 0 && deadline_ns > 0, "a multicast exchange and a positive peer deadline");
    int64_t threads = std::max(shard / (8 * kCtas), world * k / (8 * kCtas));
    threads = std::max<int64_t>(256, (threads + 31) / 32 * 32);
    RuntimeCheck(threads <= kMaxThreads, "a CTA covers its columns in one pass");
    Params p{};
    p.logits = static_cast<const uint16_t*>(logits.data_ptr());
    p.ld = ld;
    p.block = static_cast<int>(block);
    p.shard = static_cast<int>(shard);
    p.num_org = static_cast<int>(num_org);
    p.vocab_start = static_cast<int>(vocab_start);
    p.k = static_cast<int>(k);
    p.pool = static_cast<int>(pool);
    p.world = static_cast<int>(world);
    p.rank = static_cast<int>(rank);
    p.max_bs = static_cast<int>(max_bs);
    p.row_words = row_words;
    p.mc = reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(mc));
    p.xbuf = static_cast<uint32_t*>(xbuf.data_ptr());
    p.epoch = static_cast<uint32_t*>(epoch.data_ptr());
    p.base = static_cast<uint16_t*>(base.data_ptr());
    p.cand = static_cast<int64_t*>(cand.data_ptr());
    p.deadline_ns = deadline_ns;
    p.prof = prof.numel() >= kProfSlots ? static_cast<unsigned long long*>(prof.data_ptr()) : nullptr;
    const dim3 grid(kCtas, static_cast<unsigned>(bs), 1);
    switch (S) {
#define K31_POOL_HEAD_CASE(n) \
  case n:                      \
    launch<n>(p, grid, static_cast<unsigned>(threads), logits.device()); \
    break;
      K31_POOL_HEAD_CASE(1)
      K31_POOL_HEAD_CASE(2)
      K31_POOL_HEAD_CASE(3)
      K31_POOL_HEAD_CASE(4)
      K31_POOL_HEAD_CASE(5)
      K31_POOL_HEAD_CASE(6)
      K31_POOL_HEAD_CASE(7)
      K31_POOL_HEAD_CASE(8)
      K31_POOL_HEAD_CASE(9)
      K31_POOL_HEAD_CASE(10)
      K31_POOL_HEAD_CASE(11)
      K31_POOL_HEAD_CASE(12)
      K31_POOL_HEAD_CASE(13)
      K31_POOL_HEAD_CASE(14)
      K31_POOL_HEAD_CASE(15)
#undef K31_POOL_HEAD_CASE
      default:
        RuntimeCheck(false, "draft slots 1..15");
    }
  }

  template <int S>
  static void launch(const Params& p, dim3 grid, unsigned threads, DLDevice device) {
    using namespace sglang::host;
    const size_t cap = (std::max(p.k, p.pool) + 7) / 8 * 8;
    const size_t bytes = cap * (2 * S + 4);
    static size_t configured = 0;
    if (configured < bytes) {
      CHECK_CUDA(cudaFuncSetAttribute(pool_head_kernel<S>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      static_cast<int>(bytes)));
      configured = bytes;
    }
    LaunchKernel(grid, dim3(threads), device, bytes)
        .config({.use_pdl = true, .cluster_dim = dim3(kCtas, 1, 1)})(pool_head_kernel<S>, p);
  }
};

}  // namespace K31_POOL_HEAD_NS
'''
