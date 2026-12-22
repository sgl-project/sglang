// DCP sparse-attention top-2048 on AMD (wave64) with LL xGMI candidate exchange.
//
// Replaces the 4-launch sequence (dcp_local_chunk + dcp_local_merge + allgather_vec<2048> +
// dcp_global_slots_localized) with a certified LL exchange of only kCandK keys per rank
// (448 keys = 1792 B = 128 x 14 B LL lines at kWorld=8, 4.6x less xGMI traffic and 4.6x
// fewer global radix keys than 2048).
//
// Exactness:
//   - For global_len <= 2048: zero exchange; every local key is emitted directly.
//   - Fast certified path (>99.99% of rows): each rank selects its local top-kCandK keys into
//     LDS and pushes them via tagged 16-byte LL lines into peers' uncached CustomAllreduce
//     scratch while the other (kWorld - 1) thread groups poll peers in parallel. Every rank
//     runs the same 11-bit radix select over the kWorld * kCandK keys and checks the exact
//     certificate: for every rank r with local_len(r) > kCandK, min(sent keys of r) < cut_lo.
//     When this holds, zero unsent keys on any rank can reach or tie the global threshold, so
//     the top-2048 set (including ties) is mathematically identical to a full-row global select.
//   - Exact fallback (rare skewed rows where the certificate fails): 4 rounds of 256-bin (8-bit)
//     radix histogram exchange over the exact same LL scratch (74 payload lines padded to
//     kRowLines) find the exact 32-bit threshold key t*, followed by a 1-round count exchange
//     for deterministic rank-order tie quotas. Always 100% exact on every float32 input.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <hip/hip_runtime.h>
#include <tvm/ffi/container/tensor.h>

#include "../kimi_k3/comm/ll_hip.cuh"
#include <cstdint>
#include <custom_all_reduce.cuh>

#ifndef USE_ROCM
#error "dsa/dcp_ll_topk_hip.cuh is a wave64 (ROCm) kernel"
#endif

namespace sglang {
namespace dcp_ll_topk {

using namespace k3_ll;

inline constexpr int kThreads = 512;
inline constexpr int kWave = 64;
inline constexpr int kWaves = kThreads / kWave;
inline constexpr int kMergePer = 8;
inline constexpr int kTopK = 2048;
inline constexpr int kDigitBits = 11;
inline constexpr int kBins = 1 << kDigitBits;
inline constexpr int kLineBytes = 14;
inline constexpr int kFlagLines = 16;
inline constexpr int kCheckPolls = 64;
inline constexpr int kHistBins = 256;
inline constexpr int kHistBytes = kHistBins * 4;
inline constexpr int kHistLines = (kHistBytes + kLineBytes - 1) / kLineBytes;  // 74
inline constexpr int32_t kErrDeadline = 1;
inline constexpr int32_t kErrPeer = 2;

template <int kWorld>
struct CandTraits;

template <>
struct CandTraits<8> {
  static constexpr int kCandK = 448;      // 448 * 4 = 1792 = 128 * 14
  static constexpr int kRowLines = 128;   // 2 lines/thread @ 64 threads/group (1 wave/rank)
};

template <>
struct CandTraits<4> {
  static constexpr int kCandK = 784;      // 784 * 4 = 3136 = 224 * 14
  static constexpr int kRowLines = 224;   // 2 lines/thread @ 128 threads/group
};

template <>
struct CandTraits<2> {
  static constexpr int kCandK = 1400;     // 1400 * 4 = 5600 = 400 * 14
  static constexpr int kRowLines = 400;   // 2 lines/thread @ 256 threads/group
};

// 14 payload bytes in low bytes of 16.
struct Piece {
  uint32_t w[4];
};

SGL_DEVICE Piece load_piece(const uint8_t* src) {
  Piece x;
  __builtin_memcpy(&x, src, sizeof(x));
  return x;
}

SGL_DEVICE void push_line(uint4* dst, const Piece& x, uint32_t flag) {
  const uint32_t t = (flag & 0xffu) << 24;
  const llx_v4u v = {
      x.w[0],
      (x.w[1] & 0x00ffffffu) | t,
      (x.w[1] >> 24) | (x.w[2] << 8),
      (x.w[2] >> 24) | ((x.w[3] & 0xffffu) << 8) | t,
  };
  __builtin_nontemporal_store(v, reinterpret_cast<llx_v4u*>(dst));
  asm volatile("" ::: "memory");
}

SGL_DEVICE bool line_ready(const uint4& a, uint32_t flag) {
  const uint32_t f = flag & 0xffu;
  return (a.y >> 24) == f && (a.w >> 24) == f;
}

SGL_DEVICE Piece line_piece(const uint4& a) {
  return Piece{{a.x, (a.y & 0x00ffffffu) | (a.z << 24), (a.z >> 8) | (a.w << 24), (a.w >> 8) & 0xffffu}};
}

SGL_DEVICE void store_piece_14(uint8_t* dst, const Piece& x) {
  __builtin_memcpy(dst, &x.w[0], 4);
  __builtin_memcpy(dst + 4, &x.w[1], 8);
  __builtin_memcpy(dst + 12, &x.w[3], 2);
}

SGL_DEVICE uint32_t next_flag_val(uint32_t prev) {
  uint32_t f = prev + 1u;
  // Never emit 0x00 in the low byte (matches initial zeroed scratch); +2 preserves half-buffer parity (f & 1).
  if ((f & 0xffu) == 0u) f += 2u;
  return f;
}

SGL_DEVICE uint32_t ordered_key(float x) {
  const uint32_t b = __float_as_uint(x);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

SGL_DEVICE uint32_t high_bits(uint32_t u, int shift) {
  return shift >= 32 ? 0u : (u >> shift);
}

SGL_DEVICE uint32_t wave_min(uint32_t v) {
#pragma unroll
  for (int o = 32; o > 0; o >>= 1)
    v = min(v, static_cast<uint32_t>(__shfl_xor(v, o)));
  return v;
}

SGL_DEVICE uint32_t wave_max(uint32_t v) {
#pragma unroll
  for (int o = 32; o > 0; o >>= 1)
    v = max(v, static_cast<uint32_t>(__shfl_xor(v, o)));
  return v;
}

SGL_DEVICE uint32_t wave_sum(uint32_t v) {
#pragma unroll
  for (int o = 32; o > 0; o >>= 1)
    v += __shfl_xor(v, o);
  return v;
}

template <int kWorld>
struct Params {
  const float* __restrict__ logits;
  int64_t logits_stride;
  const int32_t* __restrict__ local_lens;
  const int32_t* __restrict__ global_lens;
  const int32_t* __restrict__ page_table;
  int64_t page_table_stride;
  const uint32_t* __restrict__ chunk_keys;  // optional [rows, max_chunks, kCandK]
  const int32_t* __restrict__ chunk_pos;    // optional [rows, max_chunks, kCandK]
  int32_t* __restrict__ local_out;          // [rows, kTopK]
  int32_t* __restrict__ out_len;            // [rows]
  uint4* scratch[kWorld];
  const uint4* self_scratch;
  int32_t* __restrict__ epochs;             // [max_rows]
  int32_t* __restrict__ status;             // [1]
  int64_t deadline;
  int32_t max_rows;
  int32_t num_rows;
  int32_t span;
  int32_t min_chunks;
  int32_t max_chunks;
  int32_t rank;
};

template <int kWorld>
struct Smem {
  static constexpr int kCandK = CandTraits<kWorld>::kCandK;
  static constexpr int kSlotBytes = kCandK * 4 + 16;

  // Single 2048-bin histogram (8 KiB) + union(cand_pos, fb_hist) keeps total LDS <= 25 KiB
  // for all world sizes (2, 4, 8) -> 2 resident CTAs/CU (bpsm=2, up to 480 CTAs on gfx950).
  uint32_t hist[kBins];
  alignas(16) uint8_t all_bytes[kWorld][kSlotBytes];
  union {
    int32_t cand_pos[kCandK];
    alignas(16) uint32_t fb_hist[kHistBins + 8];
  };
  uint32_t wave_sum[kWaves];
  uint32_t wave_min[kWaves];
  uint32_t wave_max[kWaves];
  uint32_t wave_cnt[kWaves];
  uint32_t wave_sum_b[kWaves];
  uint32_t pick[3];
  uint32_t rank_min[kWorld];
  uint32_t rank_eq[kWorld];
  uint32_t flag_bcast;
  uint32_t cert_bcast;

  SGL_DEVICE uint32_t* all_keys(int r) {
    return reinterpret_cast<uint32_t*>(all_bytes[r]);
  }
  SGL_DEVICE const uint32_t* all_keys(int r) const {
    return reinterpret_cast<const uint32_t*>(all_bytes[r]);
  }
};

template <int kWorld>
SGL_DEVICE int64_t row_line(const Params<kWorld>& p, uint32_t flag, int src, int row) {
  constexpr int kRowLines = CandTraits<kWorld>::kRowLines;
  return kFlagLines + ((static_cast<int64_t>(flag & 1u) * kWorld + src) * p.max_rows + row) * kRowLines;
}

template <int kWorld, bool kStop>
__attribute__((cold)) SGL_DEVICE void fail_wait(const Params<kWorld>& p) {
  if (p.status[0] == 0) p.status[0] = kErrDeadline;
#pragma nounroll
  for (int peer = 0; peer < kWorld; ++peer) {
    reinterpret_cast<volatile uint32_t*>(p.scratch[peer])[p.rank] = 1u;
  }
  if constexpr (kStop) {
    __builtin_amdgcn_s_waitcnt(0x0f70);
    *reinterpret_cast<volatile int*>(0) = 1;
  }
}

template <int kWorld>
__attribute__((cold)) SGL_DEVICE uint32_t failure_flags(const Params<kWorld>& p) {
  uint32_t own = 0, peer = 0;
#pragma nounroll
  for (int i = 0; i < (kWorld + 3) / 4; ++i) {
    const uint4 f = ll_load(p.self_scratch + i);
    const uint32_t w[4] = {f.x, f.y, f.z, f.w};
#pragma nounroll
    for (int k = 0; k < 4; ++k) {
      (4 * i + k == p.rank ? own : peer) |= w[k];
    }
  }
  return (own != 0 ? 1u : 0u) | (peer != 0 ? 2u : 0u);
}

template <int kWorld, bool kStop>
SGL_DEVICE void note_failure(const Params<kWorld>& p, uint32_t flags) {
  if constexpr (kStop) {
    *reinterpret_cast<volatile int*>(0) = 1;
  } else if (flags == 2u && p.status[0] == 0) {
    p.status[0] = kErrPeer;
  }
}

template <class Sm>
SGL_DEVICE uint32_t block_inclusive_scan(int tid, uint32_t v, Sm& sm, uint32_t* excl) {
  const int lane = tid & 63;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  uint32_t x = v;
#pragma unroll
  for (int o = 1; o < 64; o <<= 1) {
    const uint32_t y = __shfl_up(x, o);
    if (lane >= o) x += y;
  }
  if (lane == 63) sm.wave_sum[wave] = x;
  lds_barrier();
  uint32_t base = 0;
#pragma nounroll
  for (int w = 0; w < wave; ++w)
    base += sm.wave_sum[w];
  *excl = base + x - v;
  return base + x;
}

template <class Sm>
SGL_DEVICE void
block_exclusive_scan2(int tid, uint32_t a, uint32_t b, Sm& sm, uint32_t* oa, uint32_t* ob, uint32_t* ta, uint32_t* tb) {
  const int lane = tid & 63;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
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
#pragma nounroll
  for (int w = 0; w < kWaves; ++w) {
    const uint32_t s_a = sm.wave_sum[w], s_b = sm.wave_sum_b[w];
    if (w < wave) {
      base_a += s_a;
      base_b += s_b;
    }
    sum_a += s_a;
    sum_b += s_b;
  }
  const uint64_t ex = x - v;
  *oa = base_a + static_cast<uint32_t>(ex >> 32);
  *ob = base_b + static_cast<uint32_t>(ex);
  *ta = sum_a;
  *tb = sum_b;
}

template <class Sm>
SGL_DEVICE void pick_digit(int tid, uint32_t* hist, Sm& sm, int bins, uint32_t remaining, bool clear_hist = false) {
  static_assert(kBins == 4 * kThreads, "4 bins per thread");
  const int hi = bins - 1 - 4 * tid;
  const uint32_t c0 = hi >= 0 ? hist[hi] : 0u;
  const uint32_t c1 = hi >= 1 ? hist[hi - 1] : 0u;
  const uint32_t c2 = hi >= 2 ? hist[hi - 2] : 0u;
  const uint32_t c3 = hi >= 3 ? hist[hi - 3] : 0u;
  if (clear_hist) {
    if (hi >= 0) hist[hi] = 0u;
    if (hi >= 1) hist[hi - 1] = 0u;
    if (hi >= 2) hist[hi - 2] = 0u;
    if (hi >= 3) hist[hi - 3] = 0u;
  }
  uint32_t excl;
  const uint32_t incl = block_inclusive_scan(tid, c0 + c1 + c2 + c3, sm, &excl);
  if (hi >= 0 && excl < remaining && incl >= remaining) {
    if (excl + c0 >= remaining) {
      sm.pick[0] = hi;
      sm.pick[1] = excl;
      sm.pick[2] = c0;
    } else if (excl + c0 + c1 >= remaining) {
      sm.pick[0] = hi - 1;
      sm.pick[1] = excl + c0;
      sm.pick[2] = c1;
    } else if (excl + c0 + c1 + c2 >= remaining) {
      sm.pick[0] = hi - 2;
      sm.pick[1] = excl + c0 + c1;
      sm.pick[2] = c2;
    } else {
      sm.pick[0] = hi - 3;
      sm.pick[1] = excl + c0 + c1 + c2;
      sm.pick[2] = c3;
    }
  }
}

struct Threshold {
  uint32_t kmin;
  int shift;
  uint32_t prefix;
  uint32_t remaining;
};

template <int kSelect, class Keys, class Sm>
SGL_DEVICE Threshold select_threshold(int tid, Keys& keys, uint32_t& nvalid, Sm& sm) {
  const int lane = tid & 63;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  uint32_t lo = 0xFFFFFFFFu, hi = 0, cnt = 0;
  keys.for_each([&](uint32_t k, int) {
    lo = min(lo, k);
    hi = max(hi, k);
    ++cnt;
  });
  lo = wave_min(lo);
  hi = wave_max(hi);
  cnt = wave_sum(cnt);
  if (lane == 0) {
    sm.wave_min[wave] = lo;
    sm.wave_max[wave] = hi;
    sm.wave_cnt[wave] = cnt;
  }
  for (int b = tid; b < kBins; b += kThreads)
    sm.hist[b] = 0;
  lds_barrier();
  lo = 0xFFFFFFFFu;
  hi = 0;
  cnt = 0;
#pragma unroll
  for (int w = 0; w < kWaves; ++w) {
    lo = min(lo, sm.wave_min[w]);
    hi = max(hi, sm.wave_max[w]);
    cnt += sm.wave_cnt[w];
  }
  nvalid = cnt;
  Threshold t{lo, 32, 0u, min(cnt, static_cast<uint32_t>(kSelect))};
  if (cnt <= static_cast<uint32_t>(kSelect)) return t;

  const uint32_t range = hi - lo;
  t.shift = range == 0 ? 0 : 32 - __clz(range);
  for (int pass = 0; t.shift > 0; ++pass) {
    const int width = min(kDigitBits, t.shift);
    const int s = t.shift - width;
    const uint32_t mask = (1u << width) - 1u;
    if (pass == 0) {
      // Pass 0 spans the entire [lo, hi] range (high_bits(u, t.shift) == 0 always).
      // Coalesce the hottest repeated bin (0.0f in ReLU DSA logits, or bin 0) per wave
      // to eliminate 512-thread LDS atomic contention on a single histogram bin.
      const uint32_t hot_b = (t.kmin <= 0x80000000u && hi >= 0x80000000u)
          ? (((0x80000000u - t.kmin) >> s) & mask)
          : 0u;
      uint32_t hot_cnt = 0u;
      keys.for_each([&](uint32_t k, int) {
        const uint32_t b = ((k - t.kmin) >> s) & mask;
        if (b == hot_b) {
          ++hot_cnt;
        } else {
          atomicAdd(&sm.hist[b], 1u);
        }
      });
      hot_cnt = wave_sum(hot_cnt);
      if (lane == 0 && hot_cnt) atomicAdd(&sm.hist[hot_b], hot_cnt);
    } else {
      uint32_t zero_cnt = 0u;
      keys.for_each([&](uint32_t k, int) {
        const uint32_t u = k - t.kmin;
        if (high_bits(u, t.shift) == t.prefix) {
          const uint32_t b = (u >> s) & mask;
          if (b == 0u) {
            ++zero_cnt;
          } else {
            atomicAdd(&sm.hist[b], 1u);
          }
        }
      });
      zero_cnt = wave_sum(zero_cnt);
      if (lane == 0 && zero_cnt) atomicAdd(&sm.hist[0], zero_cnt);
    }
    lds_barrier();
    // Each thread reads and zeroes its 4 disjoint bins before block_inclusive_scan's barrier,
    // leaving sm.hist[0..bins-1] zeroed for the next pass (bins is monotonically non-increasing).
    pick_digit(tid, sm.hist, sm, static_cast<int>(mask) + 1, t.remaining, /*clear_hist=*/true);
    lds_barrier();
    const uint32_t digit = sm.pick[0];
    const uint32_t above = sm.pick[1];
    const uint32_t in_digit = sm.pick[2];
    t.prefix = (t.prefix << width) | digit;
    t.remaining -= above;
    t.shift = s;
    if (in_digit == t.remaining || s == 0) break;
  }
  return t;
}

template <int kSelect, class Keys, class Sm, class Emit, class Pad>
SGL_DEVICE void emit_selected(int tid, Keys& keys, const Threshold& t, uint32_t nvalid, Sm& sm, Emit emit, Pad pad) {
  uint32_t greater = 0, equal = 0;
  keys.for_each([&](uint32_t k, int) {
    const uint32_t m = high_bits(k - t.kmin, t.shift);
    greater += m > t.prefix;
    equal += m == t.prefix;
  });
  uint32_t total_greater, total_equal, og, oe;
  block_exclusive_scan2(tid, greater, equal, sm, &og, &oe, &total_greater, &total_equal);
  keys.for_each([&](uint32_t k, int id) {
    const uint32_t m = high_bits(k - t.kmin, t.shift);
    if (m > t.prefix) {
      emit(og++, k, id);
    } else if (m == t.prefix) {
      if (oe < t.remaining) emit(total_greater + oe, k, id);
      ++oe;
    }
  });
  const int filled = static_cast<int>(min(nvalid, static_cast<uint32_t>(kSelect)));
  for (int e = filled + tid; e < kSelect; e += kThreads)
    pad(e);
}

template <int kPer>
struct FloatRowKeys {
  static_assert(kPer % 4 == 0, "kPer must be a multiple of 4");
  static constexpr int kVecPer = kPer / 4;
  uint32_t key[kPer];
  const float* s;
  int n;
  int tid;
  bool vec4;

  // Keep wave-uniform base pointer in SGPRs so LLVM LICM does not hoist 64-bit
  // VGPR addresses per unrolled slot (cuts VGPRs by 20-36, preserving bpsm>=2).
  SGL_DEVICE const float* uniform_s() const {
    const uint64_t addr = reinterpret_cast<uint64_t>(s);
    const uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(addr)));
    const uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(addr >> 32)));
    return reinterpret_cast<const float*>((static_cast<uint64_t>(hi) << 32) | lo);
  }

  SGL_DEVICE void load() {
    const float* base = uniform_s();
    vec4 = (reinterpret_cast<uintptr_t>(base) & 15u) == 0u;
    int t = tid;
    asm volatile("" : "+v"(t));
    if (vec4) {
      const float4* base4 = reinterpret_cast<const float4*>(base);
      const int n4 = __builtin_amdgcn_readfirstlane(n >> 2);
#pragma unroll
      for (int j = 0; j < kVecPer; ++j) {
        if (j * kThreads > n4) break;
        const int i4 = j * kThreads + t;
        if (i4 < n4) {
          const float4 v = base4[i4];
          key[4 * j + 0] = ordered_key(v.x);
          key[4 * j + 1] = ordered_key(v.y);
          key[4 * j + 2] = ordered_key(v.z);
          key[4 * j + 3] = ordered_key(v.w);
        } else if (i4 == n4) {
          const int i = i4 << 2;
          key[4 * j + 0] = (i + 0 < n) ? ordered_key(base[i + 0]) : 0u;
          key[4 * j + 1] = (i + 1 < n) ? ordered_key(base[i + 1]) : 0u;
          key[4 * j + 2] = (i + 2 < n) ? ordered_key(base[i + 2]) : 0u;
          key[4 * j + 3] = 0u;
        }
      }
    } else {
      const int nu = __builtin_amdgcn_readfirstlane(n);
#pragma unroll
      for (int j = 0; j < kPer; ++j) {
        if (j * kThreads >= nu) break;
        const int i = j * kThreads + t;
        key[j] = i < n ? ordered_key(base[i]) : 0u;
      }
    }
  }

  template <class F>
  SGL_DEVICE void for_each(F&& f) {
    int t = tid;
    asm volatile("" : "+v"(t));
    if (vec4) {
      const int n4 = __builtin_amdgcn_readfirstlane(n >> 2);
#pragma unroll
      for (int j = 0; j < kVecPer; ++j) {
        if (j * kThreads > n4) break;
        const int i4 = j * kThreads + t;
        const int i = i4 << 2;
        if (i4 < n4) {
          f(key[4 * j + 0], i + 0);
          f(key[4 * j + 1], i + 1);
          f(key[4 * j + 2], i + 2);
          f(key[4 * j + 3], i + 3);
        } else if (i4 == n4) {
          if (i + 0 < n) f(key[4 * j + 0], i + 0);
          if (i + 1 < n) f(key[4 * j + 1], i + 1);
          if (i + 2 < n) f(key[4 * j + 2], i + 2);
        }
      }
      if (n > kPer * kThreads) {
        const float* base = uniform_s();
        const float4* base4 = reinterpret_cast<const float4*>(base);
        for (int i4 = kVecPer * kThreads + t; i4 < n4; i4 += kThreads) {
          const float4 v = base4[i4];
          const int i = i4 << 2;
          f(ordered_key(v.x), i + 0);
          f(ordered_key(v.y), i + 1);
          f(ordered_key(v.z), i + 2);
          f(ordered_key(v.w), i + 3);
        }
        const int tail = (n4 << 2) + t;
        if (tail < n) f(ordered_key(base[tail]), tail);
      }
    } else {
      const int nu = __builtin_amdgcn_readfirstlane(n);
#pragma unroll
      for (int j = 0; j < kPer; ++j) {
        if (j * kThreads >= nu) break;
        const int i = j * kThreads + t;
        if (i < n) f(key[j], i);
      }
      if (n > kPer * kThreads) {
        const float* base = uniform_s();
        for (int i = kPer * kThreads + t; i < n; i += kThreads)
          f(ordered_key(base[i]), i);
      }
    }
  }
};

template <int kPer>
struct U32RowKeys {
  static_assert(kPer <= 32, "valid mask fits in uint32_t");
  uint32_t key[kPer];
  uint32_t valid;
  const uint32_t* s;
  const int32_t* pos;
  int n;
  int tid;

  SGL_DEVICE void load() {
    valid = 0u;
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
      const int i = j * kThreads + tid;
      if (i < n && pos[i] >= 0) {
        key[j] = s[i];
        valid |= (1u << j);
      } else {
        key[j] = 0u;
      }
    }
  }

  template <class F>
  SGL_DEVICE void for_each(F&& f) {
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
      if ((valid >> j) & 1u) {
        const int i = j * kThreads + tid;
        f(key[j], i);
      }
    }
    for (int i = kPer * kThreads + tid; i < n; i += kThreads) {
      if (pos[i] >= 0) f(s[i], i);
    }
  }
};

template <int kWorld>
struct GatheredCandKeys {
  static constexpr int kCandK = CandTraits<kWorld>::kCandK;
  static constexpr int kGroupThreads = kThreads / kWorld;
  static constexpr int kPer = (kCandK + kGroupThreads - 1) / kGroupThreads;
  static_assert(kPer <= 8, "small register footprint");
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

template <int kPer>
SGL_DEVICE int local_chunk_count(int len, int min_chunks, int max_chunks) {
  constexpr int kChunk = kPer * kThreads;
  const int n = (len + kChunk - 1) / kChunk;
  return n < min_chunks ? 1 : min(n, max_chunks);
}

// Exchange kRowLines LL lines of payload across all kWorld ranks for row `row` at epoch `flag`.
// Source payload is in `src_bytes` (only lines < payload_lines read; lines >= payload_lines send 0).
// Received payloads for each peer g != rank are written into `sm.all_bytes[g]` (only lines < payload_lines).
template <int kWorld, bool kStop>
SGL_DEVICE void ll_exchange_lines(
    int tid,
    const Params<kWorld>& p,
    Smem<kWorld>& sm,
    uint32_t flag,
    int row,
    const uint8_t* src_bytes,
    int payload_lines) {
  constexpr int kRowLines = CandTraits<kWorld>::kRowLines;
  constexpr int kGroupThreads = kThreads / kWorld;
  constexpr int kGroupWaves = kGroupThreads / kWave;
  constexpr int kLinesPerThr = (kRowLines + kGroupThreads - 1) / kGroupThreads;
  static_assert(kLinesPerThr <= 4, "small line batch per thread");
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int g = wave / kGroupWaves;
  const int l = tid - g * kGroupThreads;
  // All (kWorld - 1) non-self groups push AND poll their XOR-rotated peer in parallel:
  // 7x higher push parallelism (only 2 remote NT stores/thread at kWorld=8 instead of 14
  // serialized on 1 wave) and zero 7-to-1 xGMI incast across ranks.
  if (g < kWorld && g != p.rank) {
    const int slot_id = (g > p.rank) ? g : (g + 1);
    const int peer = __builtin_amdgcn_readfirstlane(p.rank ^ slot_id);
    const uint32_t t = (flag & 0xffu) << 24;
    const int64_t push_base = row_line(p, flag, p.rank, row);
    uint4* const peer_dst = p.scratch[peer] + push_base;

    // 1) Pre-load & pre-pack all kLinesPerThr lines from LDS, then fire back-to-back NT stores.
    llx_v4u pkts[kLinesPerThr];
#pragma unroll
    for (int k = 0; k < kLinesPerThr; ++k) {
      const int line = l + k * kGroupThreads;
      if (line < kRowLines) {
        const Piece x = (line < payload_lines) ? load_piece(src_bytes + line * kLineBytes) : Piece{{0u, 0u, 0u, 0u}};
        pkts[k] = {
            x.w[0],
            (x.w[1] & 0x00ffffffu) | t,
            (x.w[1] >> 24) | (x.w[2] << 8),
            (x.w[2] >> 24) | ((x.w[3] & 0xffffu) << 8) | t,
        };
      }
    }
#pragma unroll
    for (int k = 0; k < kLinesPerThr; ++k) {
      const int line = l + k * kGroupThreads;
      if (line < kRowLines) {
        __builtin_nontemporal_store(pkts[k], reinterpret_cast<llx_v4u*>(peer_dst + line));
      }
    }
    asm volatile("" ::: "memory");

    // 2) Poll all kLinesPerThr incoming lines from `peer` concurrently with s_sleep backoff.
    const int64_t poll_base = row_line(p, flag, peer, row);
    uint4 a[kLinesPerThr];
    uint32_t pend = 0u;
#pragma unroll
    for (int k = 0; k < kLinesPerThr; ++k) {
      if (l + k * kGroupThreads < kRowLines) pend |= (1u << k);
    }
    uint32_t polls = 0;
    uint64_t t0 = 0;
    while (pend != 0u) {
#pragma unroll
      for (int k = 0; k < kLinesPerThr; ++k) {
        if (pend & (1u << k)) {
          a[k] = ll_load(p.self_scratch + poll_base + (l + k * kGroupThreads));
        }
      }
#pragma unroll
      for (int k = 0; k < kLinesPerThr; ++k) {
        if ((pend & (1u << k)) && line_ready(a[k], flag)) {
          pend &= ~(1u << k);
        }
      }
      if (pend != 0u) {
        if ((++polls % kCheckPolls) == 0) {
          const uint64_t now = __builtin_amdgcn_s_memrealtime();
          if (polls == kCheckPolls) t0 = now;
          if (static_cast<int64_t>(now - t0) > p.deadline) {
            fail_wait<kWorld, kStop>(p);
            break;
          }
          if (const uint32_t failed = failure_flags(p)) {
            note_failure<kWorld, kStop>(p, failed);
            break;
          }
        }
        __builtin_amdgcn_s_sleep(2);
      }
    }
#pragma unroll
    for (int k = 0; k < kLinesPerThr; ++k) {
      const int line = l + k * kGroupThreads;
      if (line < payload_lines) {
        store_piece_14(sm.all_bytes[peer] + line * kLineBytes, line_piece(a[k]));
      }
    }
  }
}

// Launch 1 (only when max_chunks > 1): per-chunk top-kCandK for every row with glen > kTopK
// (including nch == 1 short rows in a bimodal batch, so dcp_ll_topk_kernel<kChunked=true>
// never needs FloatRowKeys in its register budget).
template <int kWorld, int kPer>
__global__ __launch_bounds__(kThreads, 2) void dcp_ll_local_chunk_kernel(
    const float* __restrict__ logits,
    int64_t stride,
    const int32_t* __restrict__ local_lens,
    const int32_t* __restrict__ global_lens,
    uint32_t* __restrict__ chunk_keys,
    int32_t* __restrict__ chunk_pos,
    int min_chunks,
    int max_chunks,
    int rank) {
  constexpr int kCandK = CandTraits<kWorld>::kCandK;
  constexpr int kChunk = kPer * kThreads;
  __shared__ struct {
    uint32_t hist[kBins];
    uint32_t wave_sum[kWaves];
    uint32_t wave_min[kWaves];
    uint32_t wave_max[kWaves];
    uint32_t wave_cnt[kWaves];
    uint32_t wave_sum_b[kWaves];
    uint32_t pick[3];
  } sm;

  const int64_t row = blockIdx.x;
  const int c = static_cast<int>(blockIdx.y);
  if (global_lens[row] <= kTopK) return;
  const int len = local_lens[row];
  const int nch = local_chunk_count<kPer>(len, min_chunks, max_chunks);
  if (c >= nch) return;

  // Partition [0, len) evenly across nch chunks on 64-float (256 B) boundaries
  // so every chunk stays coalesced, 16-byte aligned for float4 loads, and balanced.
  int begin, end;
  if (nch <= 1) {
    begin = 0;
    end = len;
  } else {
    const int chunk = (((len + nch - 1) / nch) + 63) & ~63;
    begin = min(c * chunk, len);
    end = (c == nch - 1) ? len : min(begin + chunk, len);
  }
  uint32_t* ok = chunk_keys + (row * max_chunks + c) * kCandK;
  int32_t* op = chunk_pos + (row * max_chunks + c) * kCandK;

  const int tid = static_cast<int>(threadIdx.x);
  FloatRowKeys<kPer> keys;
  keys.s = logits + row * stride + begin;
  keys.n = max(end - begin, 0);
  keys.tid = tid;
  if (keys.n <= kCandK) {
    for (int e = tid; e < kCandK; e += kThreads) {
      const bool in = e < keys.n;
      ok[e] = in ? ordered_key(keys.s[e]) : 0u;
      op[e] = in ? (begin + e) * kWorld + rank : -1;
    }
    return;
  }
  keys.load();
  uint32_t nvalid;
  const Threshold t = select_threshold<kCandK>(tid, keys, nvalid, sm);
  emit_selected<kCandK>(
      tid,
      keys,
      t,
      nvalid,
      sm,
      [&](uint32_t e, uint32_t k, int i) {
        ok[e] = k;
        op[e] = (begin + i) * kWorld + rank;
      },
      [&](int e) {
        ok[e] = 0u;
        op[e] = -1;
      });
}

// Main kernel: local top-kCandK (or chunk merge) + LL push/poll + exact certified global top-2048
// + exact 4-round radix fallback on skewed rows -> compacted local KV slots and counts.
// Split on kChunked so the chunk-merge kernel never compiles FloatRowKeys<kPer> and the
// single-launch kernel never compiles U32RowKeys<kMergePer>, keeping VGPRs <= 128 (bpsm=2).
template <int kWorld, int kPer, bool kChunked, bool kStop>
__global__ __launch_bounds__(kThreads, 2) void dcp_ll_topk_kernel(const Params<kWorld> p) {
  constexpr int kCandK = CandTraits<kWorld>::kCandK;
  constexpr int kRowLines = CandTraits<kWorld>::kRowLines;
  constexpr int kGroupThreads = kThreads / kWorld;
  constexpr int kGroupWaves = kGroupThreads / kWave;
  __shared__ Smem<kWorld> sm;

  for (int row = static_cast<int>(blockIdx.x); row < p.num_rows;
       row += static_cast<int>(gridDim.x)) {
    if (row != static_cast<int>(blockIdx.x)) lds_barrier();
    // Prevent LLVM LICM from hoisting 40+ cheap tid/lane derived constants and addresses
    // across all stages of the persistent row loop (emits 0 instructions).
    int tid = static_cast<int>(threadIdx.x);
    asm volatile("" : "+v"(tid));
    const int glen = p.global_lens[row];
    const int llen = p.local_lens[row];
    const int32_t* pt = p.page_table + static_cast<int64_t>(row) * p.page_table_stride;
    int32_t* lo = p.local_out + static_cast<int64_t>(row) * kTopK;

    // Short-context fast path (global_len <= 2048): zero peer traffic, emit every local slot.
    if (glen <= kTopK) {
      const int n = min(llen, kTopK);
      for (int e = tid; e < kTopK; e += kThreads) {
        if (e < n) {
          const int pos = e * kWorld + p.rank;
          const int slot = pt[pos / p.span] * p.span + pos % p.span;
          lo[e] = slot / kWorld;
        } else {
          lo[e] = -1;
        }
      }
      if (tid == 0) p.out_len[row] = n;
      continue;
    }

  // Stage 1: select this rank's local top-kCandK into sm.all_keys(p.rank) & sm.cand_pos.
  uint32_t* my_keys = sm.all_keys(p.rank);
  if constexpr (kChunked) {
    const int nch = local_chunk_count<kPer>(llen, p.min_chunks, p.max_chunks);
    const int64_t cbase = static_cast<int64_t>(row) * p.max_chunks * kCandK;
    if (nch > 1) {
      U32RowKeys<kMergePer> keys;
      keys.s = p.chunk_keys + cbase;
      keys.pos = p.chunk_pos + cbase;
      keys.n = nch * kCandK;
      keys.tid = tid;
      keys.load();
      uint32_t nvalid;
      const Threshold t = select_threshold<kCandK>(tid, keys, nvalid, sm);
      emit_selected<kCandK>(
          tid,
          keys,
          t,
          nvalid,
          sm,
          [&](uint32_t e, uint32_t k, int i) {
            my_keys[e] = k;
            sm.cand_pos[e] = p.chunk_pos[cbase + i];
          },
          [&](int e) {
            my_keys[e] = 0u;
            sm.cand_pos[e] = -1;
          });
    } else {
      // Single-chunk row already reduced into chunk 0 by dcp_ll_local_chunk_kernel.
      for (int e = tid; e < kCandK; e += kThreads) {
        my_keys[e] = p.chunk_keys[cbase + e];
        sm.cand_pos[e] = p.chunk_pos[cbase + e];
      }
    }
  } else {
    const float* row_logits = p.logits + static_cast<int64_t>(row) * p.logits_stride;
    if (llen <= kCandK) {
      for (int e = tid; e < kCandK; e += kThreads) {
        const bool in = e < llen;
        my_keys[e] = in ? ordered_key(row_logits[e]) : 0u;
        sm.cand_pos[e] = in ? e * kWorld + p.rank : -1;
      }
    } else {
      FloatRowKeys<kPer> keys;
      keys.s = row_logits;
      keys.n = llen;
      keys.tid = tid;
      keys.load();
      uint32_t nvalid;
      const Threshold t = select_threshold<kCandK>(tid, keys, nvalid, sm);
      emit_selected<kCandK>(
          tid,
          keys,
          t,
          nvalid,
          sm,
          [&](uint32_t e, uint32_t k, int i) {
            my_keys[e] = k;
            sm.cand_pos[e] = i * kWorld + p.rank;
          },
          [&](int e) {
            my_keys[e] = 0u;
            sm.cand_pos[e] = -1;
          });
    }
  }
  if (tid == 0) sm.flag_bcast = next_flag_val(static_cast<uint32_t>(p.epochs[row]));
  lds_barrier();
  uint32_t flag = sm.flag_bcast;

  // Stage 2: parallel LL push (group p.rank) and peer poll (other kWorld - 1 groups).
  ll_exchange_lines<kWorld, kStop>(tid, p, sm, flag, row, sm.all_bytes[p.rank], kRowLines);
  lds_barrier();

  // Stage 3: global top-2048 over kWorld * kCandK keys + per-rank min in a single coalesced pass.
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int g = wave / kGroupWaves;
  const int l = tid - g * kGroupThreads;
  GatheredCandKeys<kWorld> gkeys;
  gkeys.valid = 0u;
  if (g < kWorld) {
    const int r_len = (glen + kWorld - 1 - g) / kWorld;
    const int nr = min(r_len, kCandK);
    const uint32_t* rk = sm.all_keys(g);
    uint32_t mn = 0xFFFFFFFFu;
#pragma unroll
    for (int j = 0; j < GatheredCandKeys<kWorld>::kPer; ++j) {
      const int e = l + j * kGroupThreads;
      gkeys.key[j] = 0u;
      if (e < nr) {
        const uint32_t k = rk[e];
        gkeys.key[j] = k;
        gkeys.valid |= (1u << j);
        mn = min(mn, k);
      }
    }
    mn = wave_min(mn);
    if constexpr (kGroupWaves == 1) {
      // One wave per rank (kWorld == 8): write rank_min directly; select_threshold's
      // internal lds_barrier() orders visibility before tid == 0 checks the certificate.
      if ((l & 63) == 0) sm.rank_min[g] = mn;
    } else {
      if ((l & 63) == 0) sm.wave_min[wave] = mn;
    }
  }
  if constexpr (kGroupWaves > 1) {
    lds_barrier();
    if (tid < kWorld) {
      uint32_t mn = 0xFFFFFFFFu;
#pragma unroll
      for (int w = 0; w < kGroupWaves; ++w) {
        mn = min(mn, sm.wave_min[tid * kGroupWaves + w]);
      }
      sm.rank_min[tid] = mn;
    }
    lds_barrier();
  }

  uint32_t nvalid;
  const Threshold t = select_threshold<kTopK>(tid, gkeys, nvalid, sm);
  if (tid == 0) {
    bool ok = (nvalid > static_cast<uint32_t>(kTopK)) && (t.shift < 32);
    if (ok) {
      const uint32_t cut_lo = t.kmin + (t.prefix << t.shift);
#pragma unroll
      for (int r = 0; r < kWorld; ++r) {
        const int r_len = (glen + kWorld - 1 - r) / kWorld;
        if (r_len > kCandK && sm.rank_min[r] >= cut_lo) {
          ok = false;
        }
      }
    }
    sm.cert_bcast = ok ? 1u : 0u;
  }
  lds_barrier();

  // Stage 4A: Certified fast emit (>99.99% of rows).
  if (sm.cert_bcast != 0u) {
    // Per-rank count of keys in the threshold tie bin directly from register-resident gkeys (0 LDS reads).
    if (g < kWorld) {
      uint32_t eqc = 0u;
      gkeys.for_each([&](uint32_t k, int) {
        eqc += (high_bits(k - t.kmin, t.shift) == t.prefix) ? 1u : 0u;
      });
      eqc = wave_sum(eqc);
      if constexpr (kGroupWaves == 1) {
        if ((l & 63) == 0) sm.rank_eq[g] = eqc;
      } else {
        if ((l & 63) == 0) sm.wave_cnt[wave] = eqc;
      }
    }
    lds_barrier();
    if constexpr (kGroupWaves > 1) {
      if (tid < kWorld) {
        uint32_t eqc = 0u;
#pragma unroll
        for (int w = 0; w < kGroupWaves; ++w) {
          eqc += sm.wave_cnt[tid * kGroupWaves + w];
        }
        sm.rank_eq[tid] = eqc;
      }
      lds_barrier();
    }

    uint32_t eq_before = 0u;
#pragma nounroll
    for (int r = 0; r < p.rank; ++r) {
      eq_before += sm.rank_eq[r];
    }
    const uint32_t quota = (t.remaining > eq_before) ? min(sm.rank_eq[p.rank], t.remaining - eq_before) : 0u;

    const int n_own = min(llen, kCandK);
    uint32_t own_gt = 0u, own_eq = 0u;
    for (int e = tid; e < n_own; e += kThreads) {
      const uint32_t m = high_bits(my_keys[e] - t.kmin, t.shift);
      own_gt += (m > t.prefix) ? 1u : 0u;
      own_eq += (m == t.prefix) ? 1u : 0u;
    }
    uint32_t og, oe, total_gt, total_eq;
    block_exclusive_scan2(tid, own_gt, own_eq, sm, &og, &oe, &total_gt, &total_eq);
    for (int e = tid; e < n_own; e += kThreads) {
      const uint32_t m = high_bits(my_keys[e] - t.kmin, t.shift);
      if (m > t.prefix) {
        const int pos = sm.cand_pos[e];
        const int slot = pt[pos / p.span] * p.span + pos % p.span;
        lo[og++] = slot / kWorld;
      } else if (m == t.prefix) {
        if (oe < quota) {
          const int pos = sm.cand_pos[e];
          const int slot = pt[pos / p.span] * p.span + pos % p.span;
          lo[total_gt + oe] = slot / kWorld;
        }
        ++oe;
      }
    }
    const uint32_t local_n = total_gt + quota;
    for (int e = static_cast<int>(local_n) + tid; e < kTopK; e += kThreads) {
      lo[e] = -1;
    }
    if (tid == 0) {
      p.out_len[row] = static_cast<int32_t>(local_n);
      p.epochs[row] = static_cast<int32_t>(flag);
    }
    continue;
  }

  // Stage 4B: Exact 4-round 256-bin radix histogram fallback (0% approximation, handles arbitrary skew).
  const float* row_logits = p.logits + static_cast<int64_t>(row) * p.logits_stride;
  uint32_t g_prefix = 0u;
  uint32_t g_rem = static_cast<uint32_t>(kTopK);
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - 8 * pass;
    flag = next_flag_val(flag);
    if (tid < kHistBins) sm.fb_hist[tid] = 0u;
    lds_barrier();
    for (int i = tid; i < llen; i += kThreads) {
      const uint32_t k = ordered_key(row_logits[i]);
      if (pass == 0 || (k >> (shift + 8)) == g_prefix) {
        atomicAdd(&sm.fb_hist[(k >> shift) & 0xFFu], 1u);
      }
    }
    lds_barrier();
    ll_exchange_lines<kWorld, kStop>(
        tid, p, sm, flag, row, reinterpret_cast<const uint8_t*>(sm.fb_hist), kHistLines);
    if (tid < kHistBins) sm.all_keys(p.rank)[tid] = sm.fb_hist[tid];
    lds_barrier();
    if (tid < kHistBins) {
      uint32_t sum = 0u;
#pragma unroll
      for (int r = 0; r < kWorld; ++r) {
        sum += sm.all_keys(r)[tid];
      }
      sm.hist[tid] = sum;
    }
    lds_barrier();
    pick_digit(tid, sm.hist, sm, kHistBins, g_rem);
    lds_barrier();
    g_prefix = (g_prefix << 8) | sm.pick[0];
    g_rem -= sm.pick[1];
  }

  // Final 1-round exchange of per-rank tie counts at exact 32-bit threshold t_star = g_prefix.
  const uint32_t t_star = g_prefix;
  uint32_t th_gt = 0u, th_eq = 0u;
  for (int i = tid; i < llen; i += kThreads) {
    const uint32_t k = ordered_key(row_logits[i]);
    th_gt += (k > t_star) ? 1u : 0u;
    th_eq += (k == t_star) ? 1u : 0u;
  }
  uint32_t og, oe, total_gt, total_eq;
  block_exclusive_scan2(tid, th_gt, th_eq, sm, &og, &oe, &total_gt, &total_eq);
  if (tid == 0) {
    sm.fb_hist[0] = total_gt;
    sm.fb_hist[1] = total_eq;
    sm.fb_hist[2] = 0u;
    sm.fb_hist[3] = 0u;
  }
  flag = next_flag_val(flag);
  lds_barrier();
  ll_exchange_lines<kWorld, kStop>(tid, p, sm, flag, row, reinterpret_cast<const uint8_t*>(sm.fb_hist), 1);
  if (tid < 2) sm.all_keys(p.rank)[tid] = sm.fb_hist[tid];
  lds_barrier();

  uint32_t eq_before = 0u;
#pragma nounroll
  for (int r = 0; r < p.rank; ++r) {
    eq_before += sm.all_keys(r)[1];
  }
  const uint32_t quota = (g_rem > eq_before) ? min(total_eq, g_rem - eq_before) : 0u;
  for (int i = tid; i < llen; i += kThreads) {
    const uint32_t k = ordered_key(row_logits[i]);
    if (k > t_star) {
      const int pos = i * kWorld + p.rank;
      const int slot = pt[pos / p.span] * p.span + pos % p.span;
      lo[og++] = slot / kWorld;
    } else if (k == t_star) {
      if (oe < quota) {
        const int pos = i * kWorld + p.rank;
        const int slot = pt[pos / p.span] * p.span + pos % p.span;
        lo[total_gt + oe] = slot / kWorld;
      }
      ++oe;
    }
  }
  const uint32_t local_n = total_gt + quota;
  for (int e = static_cast<int>(local_n) + tid; e < kTopK; e += kThreads) {
    lo[e] = -1;
  }
  if (tid == 0) {
    p.out_len[row] = static_cast<int32_t>(local_n);
    p.epochs[row] = static_cast<int32_t>(flag);
  }
  }  // for (row)
}

template <int kWorld, int kPer, bool kChunked, bool kStop>
inline int max_resident_ctas(int dev_id) {
  static constexpr int kMaxDev = 16;
  static int s_cap[kMaxDev] = {0};
  if (dev_id >= 0 && dev_id < kMaxDev && s_cap[dev_id] > 0) return s_cap[dev_id];
  int ncu = 0, bpsm = 0;
  if (hipDeviceGetAttribute(&ncu, hipDeviceAttributeMultiprocessorCount, dev_id) != hipSuccess || ncu <= 0) {
    ncu = 64;
  }
  if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
          &bpsm,
          reinterpret_cast<const void*>(dcp_ll_topk_kernel<kWorld, kPer, kChunked, kStop>),
          kThreads,
          0) != hipSuccess ||
      bpsm <= 0) {
    bpsm = 1;
  }
  int cap = ncu * bpsm;
  // Leave headroom (32 CTAs on 256-CU gfx950 -> 480 at bpsm=2, single wave up to c80 L=6)
  // so concurrent HiCache/DMA kernels on another stream never starve co-residency.
  if (cap > 64) cap -= 32;
  if (dev_id >= 0 && dev_id < kMaxDev) s_cap[dev_id] = cap;
  return cap;
}

template <int kWorld, int kSinglePer, int kChunkPer, bool kStop>
struct DcpLLTopKKernel {
  static void run_chunked(
      int64_t comm,
      const tvm::ffi::TensorView logits,
      const tvm::ffi::TensorView local_lens,
      const tvm::ffi::TensorView global_lens,
      const tvm::ffi::TensorView page_table,
      const tvm::ffi::TensorView chunk_keys,
      const tvm::ffi::TensorView chunk_pos,
      const tvm::ffi::TensorView local_out,
      const tvm::ffi::TensorView out_len,
      const tvm::ffi::TensorView epochs,
      const tvm::ffi::TensorView status,
      int64_t deadline,
      int64_t span,
      int64_t min_chunks) {
    using namespace host;
    const int64_t rows = local_lens.size(0);
    if (rows == 0) return;
    const int64_t max_rows = epochs.size(0);
    RuntimeCheck(rows <= max_rows, "DCP LL topk takes ", max_rows, " rows, got ", rows);
    RuntimeCheck(logits.stride(1) == 1 && logits.size(0) >= rows, "logits layout");
    RuntimeCheck(page_table.stride(1) == 1 && page_table.size(0) >= rows, "page_table layout");
    RuntimeCheck(local_out.is_contiguous() && local_out.size(0) == rows && local_out.size(1) == kTopK, "local_out shape");
    RuntimeCheck(out_len.is_contiguous() && out_len.size(0) == rows, "out_len shape");
    auto* communicator = reinterpret_cast<aiter::CustomAllreduce*>(comm);
    RuntimeCheck(communicator->world_size_ == kWorld, "DCP LL topk built for ", kWorld, " ranks");
    const int64_t max_chunks = chunk_keys.size(1);
    RuntimeCheck(chunk_keys.size(0) == rows && chunk_keys.size(2) == CandTraits<kWorld>::kCandK, "chunk_keys shape");
    RuntimeCheck(chunk_pos.size(0) == rows && chunk_pos.size(1) == max_chunks && chunk_pos.size(2) == CandTraits<kWorld>::kCandK, "chunk_pos shape");

    LaunchKernel(dim3(static_cast<uint32_t>(rows), static_cast<uint32_t>(max_chunks)), kThreads, logits.device())(
        dcp_ll_local_chunk_kernel<kWorld, kChunkPer>,
        static_cast<const float*>(logits.data_ptr()),
        logits.stride(0),
        static_cast<const int32_t*>(local_lens.data_ptr()),
        static_cast<const int32_t*>(global_lens.data_ptr()),
        static_cast<uint32_t*>(chunk_keys.data_ptr()),
        static_cast<int32_t*>(chunk_pos.data_ptr()),
        static_cast<int>(min_chunks),
        static_cast<int>(max_chunks),
        communicator->rank_);

    Params<kWorld> p{};
    p.logits = static_cast<const float*>(logits.data_ptr());
    p.logits_stride = logits.stride(0);
    p.local_lens = static_cast<const int32_t*>(local_lens.data_ptr());
    p.global_lens = static_cast<const int32_t*>(global_lens.data_ptr());
    p.page_table = static_cast<const int32_t*>(page_table.data_ptr());
    p.page_table_stride = page_table.stride(0);
    p.chunk_keys = static_cast<const uint32_t*>(chunk_keys.data_ptr());
    p.chunk_pos = static_cast<const int32_t*>(chunk_pos.data_ptr());
    p.local_out = static_cast<int32_t*>(local_out.data_ptr());
    p.out_len = static_cast<int32_t*>(out_len.data_ptr());
    for (int i = 0; i < kWorld; ++i) {
      p.scratch[i] =
          reinterpret_cast<uint4*>(reinterpret_cast<char*>(communicator->sg_.signals[i]) + sizeof(aiter::Signal));
    }
    p.self_scratch = p.scratch[communicator->rank_];
    p.epochs = static_cast<int32_t*>(epochs.data_ptr());
    p.status = static_cast<int32_t*>(status.data_ptr());
    p.deadline = deadline;
    p.max_rows = static_cast<int32_t>(max_rows);
    p.num_rows = static_cast<int32_t>(rows);
    p.span = static_cast<int32_t>(span);
    p.min_chunks = static_cast<int32_t>(min_chunks);
    p.max_chunks = static_cast<int32_t>(max_chunks);
    p.rank = communicator->rank_;

    const DLDevice dev = logits.device();
    const int64_t grid_ctas = std::min<int64_t>(rows, max_resident_ctas<kWorld, kChunkPer, true, kStop>(dev.device_id));
    LaunchKernel(static_cast<uint32_t>(grid_ctas), kThreads, dev)(
        dcp_ll_topk_kernel<kWorld, kChunkPer, true, kStop>, p);
  }

  static void run_single(
      int64_t comm,
      const tvm::ffi::TensorView logits,
      const tvm::ffi::TensorView local_lens,
      const tvm::ffi::TensorView global_lens,
      const tvm::ffi::TensorView page_table,
      const tvm::ffi::TensorView local_out,
      const tvm::ffi::TensorView out_len,
      const tvm::ffi::TensorView epochs,
      const tvm::ffi::TensorView status,
      int64_t deadline,
      int64_t span) {
    using namespace host;
    const int64_t rows = local_lens.size(0);
    if (rows == 0) return;
    const int64_t max_rows = epochs.size(0);
    RuntimeCheck(rows <= max_rows, "DCP LL topk takes ", max_rows, " rows, got ", rows);
    RuntimeCheck(logits.stride(1) == 1 && logits.size(0) >= rows, "logits layout");
    RuntimeCheck(page_table.stride(1) == 1 && page_table.size(0) >= rows, "page_table layout");
    RuntimeCheck(local_out.is_contiguous() && local_out.size(0) == rows && local_out.size(1) == kTopK, "local_out shape");
    RuntimeCheck(out_len.is_contiguous() && out_len.size(0) == rows, "out_len shape");
    auto* communicator = reinterpret_cast<aiter::CustomAllreduce*>(comm);
    RuntimeCheck(communicator->world_size_ == kWorld, "DCP LL topk built for ", kWorld, " ranks");

    Params<kWorld> p{};
    p.logits = static_cast<const float*>(logits.data_ptr());
    p.logits_stride = logits.stride(0);
    p.local_lens = static_cast<const int32_t*>(local_lens.data_ptr());
    p.global_lens = static_cast<const int32_t*>(global_lens.data_ptr());
    p.page_table = static_cast<const int32_t*>(page_table.data_ptr());
    p.page_table_stride = page_table.stride(0);
    p.chunk_keys = nullptr;
    p.chunk_pos = nullptr;
    p.local_out = static_cast<int32_t*>(local_out.data_ptr());
    p.out_len = static_cast<int32_t*>(out_len.data_ptr());
    for (int i = 0; i < kWorld; ++i) {
      p.scratch[i] =
          reinterpret_cast<uint4*>(reinterpret_cast<char*>(communicator->sg_.signals[i]) + sizeof(aiter::Signal));
    }
    p.self_scratch = p.scratch[communicator->rank_];
    p.epochs = static_cast<int32_t*>(epochs.data_ptr());
    p.status = static_cast<int32_t*>(status.data_ptr());
    p.deadline = deadline;
    p.max_rows = static_cast<int32_t>(max_rows);
    p.num_rows = static_cast<int32_t>(rows);
    p.span = static_cast<int32_t>(span);
    p.min_chunks = 1;
    p.max_chunks = 1;
    p.rank = communicator->rank_;

    const DLDevice dev = logits.device();
    const int64_t grid_ctas = std::min<int64_t>(rows, max_resident_ctas<kWorld, kSinglePer, false, kStop>(dev.device_id));
    LaunchKernel(static_cast<uint32_t>(grid_ctas), kThreads, dev)(
        dcp_ll_topk_kernel<kWorld, kSinglePer, false, kStop>, p);
  }
};

}  // namespace dcp_ll_topk
}  // namespace sglang
