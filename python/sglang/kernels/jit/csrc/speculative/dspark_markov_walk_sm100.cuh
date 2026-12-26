// SPDX-License-Identifier: Apache-2.0
// Int8 DSpark markov walk for SM100 using tcgen05.mma.cta_group::1.kind::i8.
// Streams W2 via 2D TMA and base logits via 3D TMA with greedy and sampling epilogues.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/sampling.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>
#include <sgl_kernel/ptx/tcgen05.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace sglang::dspark_markov_walk_sm100 {

namespace ptx_base = device::ptx;
using tcgen05 = device::ptx::TCGen05<1>;
using device::sampling::gumbel2_fast;
using device::sampling::philox;
using device::sampling::uniform_23bit;

inline constexpr int32_t kMaxSteps = 256;
inline constexpr int32_t kURowWords = 132;
inline constexpr int32_t kURowBytes = kURowWords * 4;
inline constexpr int32_t kMaxBatch = 128;
inline constexpr int32_t kPairWords = 16;
inline constexpr int32_t kTileRows = 128;
inline constexpr int32_t kRank = 256;
inline constexpr int32_t kHalfRank = 128;
inline constexpr int32_t kTileHalfBytes = kTileRows * kHalfRank;  // 16 KiB
inline constexpr int32_t kTileBytes = kTileRows * kRank;          // 32 KiB
inline constexpr int32_t kTmemBufs = 2;
inline constexpr int32_t kBaseBufs = 2;
inline constexpr int32_t kMaxTiles = 32;
inline constexpr uint32_t kSmemBudget = 227 * 1024;

namespace ptx {

SGL_DEVICE uint64_t ld_relaxed_u64(const uint64_t* ptr) {
  uint64_t value;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1]\x3b" : "=l"(value) : "l"(ptr) : "memory");
  return value;
}

SGL_DEVICE uint64_t ld_acquire_u64(const uint64_t* ptr) {
  uint64_t value;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1]\x3b" : "=l"(value) : "l"(ptr) : "memory");
  return value;
}

SGL_DEVICE void st_relaxed_u64(uint64_t* ptr, uint64_t value) {
  asm volatile("st.relaxed.gpu.global.u64 [%0], %1\x3b" ::"l"(ptr), "l"(value) : "memory");
}

SGL_DEVICE void red_relaxed_max_u64(uint64_t* ptr, uint64_t value) {
  asm volatile("red.relaxed.gpu.global.max.u64 [%0], %1\x3b" ::"l"(ptr), "l"(value) : "memory");
}

SGL_DEVICE void red_release_add_u64(uint64_t* ptr, uint64_t value) {
  asm volatile("red.release.gpu.global.add.u64 [%0], %1\x3b" ::"l"(ptr), "l"(value) : "memory");
}

SGL_DEVICE uint64_t create_policy_evict_first() {
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0\x3b" : "=l"(policy));
  return policy;
}

SGL_DEVICE uint64_t create_policy_evict_last() {
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0\x3b" : "=l"(policy));
  return policy;
}

SGL_DEVICE void prefetch_l2_evict_last(const void* ptr) {
  asm volatile("prefetch.global.L2::evict_last [%0]\x3b" ::"l"(ptr));
}

SGL_DEVICE void fence_mbarrier_init() {
  asm volatile("fence.mbarrier_init.release.cluster\x3b" ::: "memory");
}

SGL_DEVICE void mbar_wait(uint64_t* bar, uint32_t parity) {
  uint32_t done = 0;
  do {
    asm volatile(
        "{\n\t.reg .pred p\x3b\n\tmbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%1], %2\x3b\n\t"
        "selp.u32 %0, 1, 0, p\x3b\n\t}"
        : "=r"(done)
        : "r"(ptx_base::to_shared(bar)), "r"(parity)
        : "memory");
  } while (!done);
}

SGL_DEVICE void bar_sync_named(uint32_t id, uint32_t count) {
  asm volatile("bar.sync %0, %1\x3b" ::"r"(id), "r"(count) : "memory");
}

SGL_DEVICE void
tma_load_2d_hint(uint32_t dst, const CUtensorMap* tmap, int32_t x, int32_t y, uint64_t* bar, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, "
      "%3}], [%4], %5\x3b" ::"r"(dst),
      "l"(tmap),
      "r"(x),
      "r"(y),
      "r"(ptx_base::to_shared(bar)),
      "l"(policy)
      : "memory");
}

SGL_DEVICE void tma_load_3d_hint(
    uint32_t dst, const CUtensorMap* tmap, int32_t c0, int32_t c1, int32_t c2, uint64_t* bar, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, "
      "%3, %4}], [%5], %6\x3b" ::"r"(dst),
      "l"(tmap),
      "r"(c0),
      "r"(c1),
      "r"(c2),
      "r"(ptx_base::to_shared(bar)),
      "l"(policy)
      : "memory");
}

SGL_DEVICE void cp_async_bulk_g2s(void* smem, const void* gmem, uint32_t bytes, uint64_t* bar, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4\x3b" ::"r"(
          ptx_base::to_shared(smem)),
      "l"(gmem),
      "r"(bytes),
      "r"(ptx_base::to_shared(bar)),
      "l"(policy)
      : "memory");
}

SGL_DEVICE void st_hint_v4(void* ptr, uint4 value, uint64_t policy) {
  asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5\x3b" ::"l"(ptr),
               "r"(value.x),
               "r"(value.y),
               "r"(value.z),
               "r"(value.w),
               "l"(policy)
               : "memory");
}

SGL_DEVICE uint4 ld_nc_v4(const void* ptr) {
  uint4 value;
  asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4]\x3b"
               : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
               : "l"(ptr));
  return value;
}

SGL_DEVICE float ex2_approx_ftz(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1\x3b" : "=f"(y) : "f"(x));
  return y;
}

SGL_DEVICE uint32_t warp_redux_max_u32(uint32_t val) {
  uint32_t out;
  asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff\x3b" : "=r"(out) : "r"(val));
  return out;
}

SGL_DEVICE uint32_t bf16x2_max(uint32_t a, uint32_t b) {
  uint32_t out;
  asm("max.bf16x2 %0, %1, %2\x3b" : "=r"(out) : "r"(a), "r"(b));
  return out;
}

SGL_DEVICE uint32_t bf16x8_max(uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3) {
  uint32_t m;
  asm("{\n\t.reg .b32 a, b\x3b\n\t"
      "max.bf16x2 a, %1, %2\x3b\n\tmax.bf16x2 b, %3, %4\x3b\n\tmax.bf16x2 a, a, b\x3b\n\t"
      "prmt.b32 b, a, a, 0x1032\x3b\n\tmax.bf16x2 %0, a, b\x3b\n\t}"
      : "=r"(m)
      : "r"(p0), "r"(p1), "r"(p2), "r"(p3));
  return m;
}

SGL_DEVICE int32_t bf16x8_first_eq(uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3, uint32_t m) {
  int32_t row;
  asm("{\n\t.reg .pred e0, e1, e2, e3, e4, e5, e6, e7\x3b\n\t"
      "setp.eq.bf16x2 e0|e1, %1, %5\x3b\n\tsetp.eq.bf16x2 e2|e3, %2, %5\x3b\n\t"
      "setp.eq.bf16x2 e4|e5, %3, %5\x3b\n\tsetp.eq.bf16x2 e6|e7, %4, %5\x3b\n\t"
      "mov.b32 %0, 7\x3b\n\t@e6 mov.b32 %0, 6\x3b\n\t@e5 mov.b32 %0, 5\x3b\n\t@e4 mov.b32 %0, 4\x3b\n\t"
      "@e3 mov.b32 %0, 3\x3b\n\t@e2 mov.b32 %0, 2\x3b\n\t@e1 mov.b32 %0, 1\x3b\n\t@e0 mov.b32 %0, 0\x3b\n\t}"
      : "=r"(row)
      : "r"(p0), "r"(p1), "r"(p2), "r"(p3), "r"(m));
  return row;
}

SGL_DEVICE uint32_t bf16x2_pack_rn(float lo, float hi) {
  const bf16x2_t v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}

// Strict bf16x2 max update keeping the smallest tile index on ties and ignoring NaN / -inf.
SGL_DEVICE void update_max_bf16x2(uint32_t& cur_m2, uint32_t& cur_t2, uint32_t cand_m2, uint32_t t_u32) {
  asm("{\n\t.reg .pred p0, p1\x3b\n\t"
      "setp.gt.bf16x2 p0|p1, %2, %0\x3b\n\t"
      "max.bf16x2 %0, %0, %2\x3b\n\t"
      "@p0 prmt.b32 %1, %1, %3, 0x3254\x3b\n\t"
      "@p1 prmt.b32 %1, %1, %3, 0x5410\x3b\n\t}"
      : "+r"(cur_m2), "+r"(cur_t2)
      : "r"(cand_m2), "r"(t_u32));
}

template <uint32_t M, uint32_t N>
SGL_DEVICE tcgen05::InstrDesc make_instr_desc_i8() {
  static_assert((M == 64 || M == 128) && (N == 8 || (N % 16 == 0 && N >= 16 && N <= 256)));
  tcgen05::InstrDesc desc{};
  desc.c_format = 2;  // S32
  desc.a_format = 1;  // INT8
  desc.b_format = 1;  // INT8
  desc.n_dim = N >> 3;
  desc.m_dim = M >> 4;
  return desc;
}

SGL_DEVICE void mma_i8_ss(uint32_t taddr_d, uint64_t adesc, uint64_t bdesc, uint32_t idesc, uint32_t accumulate) {
  const uint32_t z = 0u;
  asm volatile(
      "{\n\t.reg .pred p\x3b\n\tsetp.ne.b32 p, %4, 0\x3b\n\t"
      "tcgen05.mma.cta_group::1.kind::i8 [%0], %1, %2, %3, {%5, %6, %7, %8}, p\x3b\n\t}" ::"r"(taddr_d),
      "l"(adesc),
      "l"(bdesc),
      "r"(idesc),
      "r"(accumulate),
      "r"(z),
      "r"(z),
      "r"(z),
      "r"(z)
      : "memory");
}

}  // namespace ptx

SGL_DEVICE uint32_t clamp_row(int64_t row, int32_t valid_rows) {
  return static_cast<uint32_t>(row < 0 ? 0 : row >= valid_rows ? valid_rows - 1 : row);
}

SGL_DEVICE float inv_temperature(float t) {
  return t > 0.f ? 1.f / fminf(fmaxf(t, 1e-5f), 1e4f) : 0.f;
}

SGL_DEVICE uint64_t pack_key(float score, uint32_t row) {
  const auto bits = __float_as_uint(score);
  const auto ordered = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
  return (static_cast<uint64_t>(ordered) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - row);
}

SGL_DEVICE uint32_t key_row(uint64_t key) {
  return 0xFFFFFFFFu - static_cast<uint32_t>(key & 0xFFFFFFFFu);
}

SGL_DEVICE void merge_mz_log2(float& m1, float& z1, float m2, float z2) {
  if (z2 == 0.f) return;
  if (z1 == 0.f) {
    m1 = m2;
    z1 = z2;
    return;
  }
  if (m2 > m1) {
    z1 = fmaf(z1, ptx::ex2_approx_ftz(m1 - m2), z2);
    m1 = m2;
  } else {
    z1 = fmaf(z2, ptx::ex2_approx_ftz(m2 - m1), z1);
  }
}

template <uint32_t N>
struct Ring {
  uint32_t stage = 0;
  uint32_t phase = 0;
  SGL_DEVICE void advance() {
    if constexpr (N == 1) {
      phase ^= 1u;
    } else if (++stage == N) {
      stage = 0;
      phase ^= 1u;
    }
  }
};

template <int32_t kRes>
struct alignas(128) ResTiles {
  uint8_t data[kRes][kTileBytes];
  uint64_t mbar[kRes];
};

template <>
struct ResTiles<0> {};

template <int32_t kBlockN_>
struct Config {
  static constexpr int32_t kBlockN = kBlockN_;
  static constexpr int32_t kMaxReq = kBlockN / 2;
  static constexpr int32_t kEpiWgs = 4;
  static constexpr int32_t kEpiWarps = 4 * kEpiWgs;
  static constexpr int32_t kEpiThreads = kEpiWarps * 32;
  static constexpr int32_t kReqPerWg = kMaxReq / kEpiWgs;
  static constexpr int32_t kPairsPerWg = kReqPerWg / 2;
  static constexpr int32_t kChunkReqs = (kReqPerWg >= 8) ? 8 : 4;
  static constexpr int32_t kNumChunks = kReqPerWg / kChunkReqs;
  static constexpr int32_t kSampItemsPerWg = kReqPerWg * 8;
  static constexpr int32_t kSampItemsPerThread = (kSampItemsPerWg <= 128) ? 1 : (kSampItemsPerWg / 128);
  static constexpr int32_t kWarpTmaW2 = kEpiWarps;
  static constexpr int32_t kWarpTmaBase = kEpiWarps + 1;
  static constexpr int32_t kWarpMma = kEpiWarps + 2;
  static constexpr int32_t kNumWarps = kEpiWarps + 3;
  static constexpr int32_t kCtaThreads = kNumWarps * 32;
  static constexpr uint32_t kTmemCols = static_cast<uint32_t>(2 * kBlockN);

  static constexpr int32_t kRing = 2;
  static constexpr int32_t kRes = (kBlockN <= 64) ? 3 : (kBlockN == 128 ? 2 : 0);

  static_assert(kBlockN == 32 || kBlockN == 64 || kBlockN == 128 || kBlockN == 256);
  static_assert(kMaxReq == kEpiWgs * kReqPerWg);
  static_assert(kReqPerWg == kNumChunks * kChunkReqs);
  static_assert(kSampItemsPerThread == 1 || kSampItemsPerThread == 2);
  static_assert(kTmemCols <= 512u && (kTmemCols & (kTmemCols - 1u)) == 0u);
};

template <int32_t kBlockN>
struct alignas(128) DynSmem {
  using Cfg = Config<kBlockN>;
  uint8_t u[2][kBlockN * kHalfRank];
  alignas(128) uint16_t base_tile[kBaseBufs][Cfg::kMaxReq][kTileRows];
  [[no_unique_address]] ResTiles<Cfg::kRes> res;
  alignas(128) uint8_t ring[Cfg::kRing][kTileBytes];
  float scale[kMaxTiles * kTileRows];
  uint64_t warp_best[4][Cfg::kMaxReq];
  uint64_t cta_best[Cfg::kMaxReq];
  float cta_m[Cfg::kMaxReq];
  float cta_z[Cfg::kMaxReq];
  uint32_t token[kMaxBatch];
  float slo[kMaxBatch];
  float inv_t[kMaxBatch];
  int32_t corr_slot[kMaxBatch];
  uint64_t mbar_scale;
  uint64_t mbar_ring_full[Cfg::kRing];
  uint64_t mbar_ring_empty[Cfg::kRing];
  uint64_t mbar_base_full[kBaseBufs];
  uint64_t mbar_base_empty[kBaseBufs];
  uint64_t mbar_u_ready;
  uint64_t mbar_tmem_full[kTmemBufs];
  uint64_t mbar_tmem_empty[kTmemBufs];
  uint32_t tmem_addr;
};

template <int32_t kBlockN>
SGL_DEVICE void gather_u_step(
    DynSmem<kBlockN>& smem,
    const uint32_t* __restrict__ w1f,
    int32_t nb,
    int32_t warp_id,
    int32_t lane_id,
    bool zero_pad) {
  using Cfg = Config<kBlockN>;
  const int32_t j = lane_id >> 2;
  const int32_t tig = lane_id & 3;
  const int32_t kh = j >> 2;
  const int32_t j_kh = j & 3;
  const uint32_t chunk0 = static_cast<uint32_t>(2 * j_kh);
  const uint32_t chunk1 = chunk0 + 1u;
  const uint32_t byte_off = static_cast<uint32_t>(4 * tig);

  const int32_t limit = zero_pad ? Cfg::kMaxReq : nb;
  for (int32_t b = warp_id; b < limit; b += Cfg::kEpiWarps) {
    const uint32_t row_hi = static_cast<uint32_t>(2 * b);
    const uint32_t row_lo = row_hi + 1u;
    const uint32_t off_hi0 = tcgen05::sw128_off(row_hi, chunk0) + byte_off;
    const uint32_t off_hi1 = tcgen05::sw128_off(row_hi, chunk1) + byte_off;
    const uint32_t off_lo0 = tcgen05::sw128_off(row_lo, chunk0) + byte_off;
    const uint32_t off_lo1 = tcgen05::sw128_off(row_lo, chunk1) + byte_off;
    if (b < nb) {
      const uint32_t* src = w1f + static_cast<size_t>(smem.token[b]) * kURowWords;
      const uint4 v = ptx::ld_nc_v4(src + lane_id * 4);
      *reinterpret_cast<uint32_t*>(smem.u[kh] + off_hi0) = v.x;
      *reinterpret_cast<uint32_t*>(smem.u[kh] + off_hi1) = v.z;
      *reinterpret_cast<uint32_t*>(smem.u[kh] + off_lo0) = v.y;
      *reinterpret_cast<uint32_t*>(smem.u[kh] + off_lo1) = v.w;
      if (lane_id == 0) {
        smem.slo[b] = __uint_as_float(__ldg(src + 129));
      }
    } else {
      *reinterpret_cast<uint32_t*>(smem.u[kh] + off_hi0) = 0u;
      *reinterpret_cast<uint32_t*>(smem.u[kh] + off_hi1) = 0u;
      *reinterpret_cast<uint32_t*>(smem.u[kh] + off_lo0) = 0u;
      *reinterpret_cast<uint32_t*>(smem.u[kh] + off_lo1) = 0u;
      if (lane_id == 0) {
        smem.slo[b] = 0.f;
      }
    }
  }
}

SGL_DEVICE void finalize_greedy_lane_pair(
    uint32_t m2,
    uint32_t t2,
    int32_t req0,
    int32_t nb,
    int32_t row_base,
    int32_t q,
    int32_t lane_id,
    uint64_t* __restrict__ best_row) {
#pragma unroll
  for (int32_t h = 0; h < 2; ++h) {
    const int32_t req = req0 + h;
    if (req >= nb) {
      continue;
    }
    const uint32_t bf_raw = (h == 0) ? (m2 & 0xFFFFu) : (m2 >> 16);
    const uint32_t best_t = (h == 0) ? (t2 & 0xFFFFu) : (t2 >> 16);
    uint32_t key32 = 0u;
    if (best_t != 0xFFFFu) {
      const uint32_t canon = (bf_raw == 0x8000u) ? 0x0000u : bf_raw;
      const uint32_t ord16 = (canon & 0x8000u) ? ((~canon) & 0xFFFFu) : (canon | 0x8000u);
      key32 = (ord16 << 10) | ((31u - best_t) << 5) | static_cast<uint32_t>(31 - lane_id);
    }
    const uint32_t best32 = ptx::warp_redux_max_u32(key32);
    if (lane_id == 0) {
      uint64_t key = 0ull;
      if (best32 != 0u) {
        const uint32_t ord16 = best32 >> 10;
        const uint32_t best_bf = (ord16 & 0x8000u) ? (ord16 & 0x7FFFu) : ((~ord16) & 0xFFFFu);
        const float val = __uint_as_float(best_bf << 16);
        const uint32_t win_t = 31u - ((best32 >> 5) & 31u);
        const uint32_t win_l = 31u - (best32 & 31u);
        const uint32_t best_v =
            static_cast<uint32_t>(row_base) + win_t * kTileRows + static_cast<uint32_t>(32 * q) + win_l;
        key = pack_key(val, best_v);
      }
      best_row[req] = key;
    }
  }
}

template <int32_t kBlockN, bool kHasBase>
SGL_DEVICE void run_greedy_tiles(
    DynSmem<kBlockN>& smem,
    Ring<kTmemBufs>& acc,
    Ring<kBaseBufs>& bring,
    uint32_t tmem_base,
    int32_t row_base,
    int32_t valid_rows,
    int32_t num_tiles,
    int32_t wg_req_base,
    int32_t nb,
    int32_t q,
    int32_t lane_id) {
  using Cfg = Config<kBlockN>;
  const int32_t row_in_tile = 32 * q + lane_id;

  uint32_t best_m2[Cfg::kPairsPerWg];
  uint32_t best_t2[Cfg::kPairsPerWg];
#pragma unroll
  for (int32_t p = 0; p < Cfg::kPairsPerWg; ++p) {
    best_m2[p] = 0xFF80FF80u;
    best_t2[p] = 0xFFFFFFFFu;
  }

  for (int32_t t = 0; t < num_tiles; ++t) {
    ptx::mbar_wait(&smem.mbar_tmem_full[acc.stage], acc.phase);
    if constexpr (kHasBase) {
      ptx::mbar_wait(&smem.mbar_base_full[bring.stage], bring.phase);
    }
    tcgen05::fence_after_thread_sync();

    const int32_t tile_row_base = row_base + t * kTileRows;
    const int32_t v = tile_row_base + row_in_tile;
    const bool row_valid = v < valid_rows;
    const float r_scale = row_valid ? smem.scale[t * kTileRows + row_in_tile] : 0.f;
    const uint32_t taddr_base = (tmem_base + acc.stage * kBlockN) + (static_cast<uint32_t>(q) << 21);
    const uint32_t t_u32 = static_cast<uint32_t>(t);
    const auto* b_tile = smem.base_tile[bring.stage];

#pragma unroll
    for (int32_t ch = 0; ch < Cfg::kNumChunks; ++ch) {
      const int32_t b0 = wg_req_base + ch * Cfg::kChunkReqs;
      int32_t d[2 * Cfg::kChunkReqs];
      tcgen05::ld_32x32b<2 * Cfg::kChunkReqs>(taddr_base + static_cast<uint32_t>(2 * b0), d);
      tcgen05::wait_ld();
      if (ch + 1 == Cfg::kNumChunks) {
        tcgen05::fence_before_thread_sync();
        if (lane_id == 0) {
          ptx_base::mbar_arrive(&smem.mbar_tmem_empty[acc.stage]);
        }
      }

      if (row_valid) {
#pragma unroll
        for (int32_t p = 0; p < Cfg::kChunkReqs / 2; ++p) {
          const int32_t r0 = b0 + 2 * p;
          const int32_t r1 = r0 + 1;
          float lg0, lg1;
          if constexpr (kHasBase) {
            const float base0 = __uint_as_float(static_cast<uint32_t>(b_tile[r0][row_in_tile]) << 16);
            const float base1 = __uint_as_float(static_cast<uint32_t>(b_tile[r1][row_in_tile]) << 16);
            lg0 = fmaf(r_scale, smem.slo[r0] * static_cast<float>(d[4 * p] * 256 + d[4 * p + 1]), base0);
            lg1 = fmaf(r_scale, smem.slo[r1] * static_cast<float>(d[4 * p + 2] * 256 + d[4 * p + 3]), base1);
          } else {
            lg0 = r_scale * (smem.slo[r0] * static_cast<float>(d[4 * p] * 256 + d[4 * p + 1]));
            lg1 = r_scale * (smem.slo[r1] * static_cast<float>(d[4 * p + 2] * 256 + d[4 * p + 3]));
          }
          const uint32_t bf01 = ptx::bf16x2_pack_rn(lg0, lg1);
          const int32_t p_idx = ch * (Cfg::kChunkReqs / 2) + p;
          ptx::update_max_bf16x2(best_m2[p_idx], best_t2[p_idx], bf01, t_u32);
        }
      }
    }

    if constexpr (kHasBase) {
      ptx_base::fence_proxy_async_shared();
      __syncwarp();
      if (lane_id == 0) {
        ptx_base::mbar_arrive(&smem.mbar_base_empty[bring.stage]);
      }
      bring.advance();
    }
    acc.advance();
  }

#pragma unroll
  for (int32_t p = 0; p < Cfg::kPairsPerWg; ++p) {
    finalize_greedy_lane_pair(best_m2[p], best_t2[p], wg_req_base + 2 * p, nb, row_base, q, lane_id, smem.warp_best[q]);
  }
}

template <int32_t kBlockN, bool kHasBase>
SGL_DEVICE void run_sampling_tiles(
    DynSmem<kBlockN>& smem,
    Ring<kTmemBufs>& acc,
    Ring<kBaseBufs>& bring,
    uint32_t tmem_base,
    int32_t row_base,
    int32_t valid_rows,
    int32_t num_tiles,
    int32_t k,
    int32_t ewg,
    int32_t q,
    int32_t lane_id,
    int32_t wg_req_base,
    int32_t nb,
    uint32_t round_lo,
    uint32_t round_hi,
    uint2 philox_key,
    bf16_t* __restrict__ corrected,
    int32_t corr_steps,
    int32_t corr_step_offset,
    int32_t ld,
    uint64_t evict_first,
    bool has_q_stats) {
  using Cfg = Config<kBlockN>;
  const int32_t row_in_tile = 32 * q + lane_id;
  const int32_t tid_wg = row_in_tile;
  const uint32_t wg_bar_id = static_cast<uint32_t>(2 + ewg);
  const bool write_corr = corrected != nullptr;

  float cur_v[Cfg::kSampItemsPerThread];
  int32_t cur_r[Cfg::kSampItemsPerThread];
  float cur_m[Cfg::kSampItemsPerThread];
  float cur_z[Cfg::kSampItemsPerThread];
  const int32_t pair_id = tid_wg & 7;
  const int32_t off0 = (pair_id >> 2) * 64 + 8 * (pair_id & 3);
  const int32_t req_base_t = wg_req_base + (tid_wg >> 3);
#pragma unroll
  for (int32_t it = 0; it < Cfg::kSampItemsPerThread; ++it) {
    cur_v[it] = -INFINITY;
    cur_r[it] = -1;
    cur_m[it] = -INFINITY;
    cur_z[it] = 0.f;
  }

  uint4 rng_shared{};
  for (int32_t t = 0; t < num_tiles; ++t) {
    ptx::mbar_wait(&smem.mbar_tmem_full[acc.stage], acc.phase);
    if constexpr (kHasBase) {
      ptx::mbar_wait(&smem.mbar_base_full[bring.stage], bring.phase);
    }
    tcgen05::fence_after_thread_sync();

    const int32_t tile_row_base = row_base + t * kTileRows;
    const int32_t v = tile_row_base + row_in_tile;
    const bool row_valid = v < valid_rows;
    const float r_scale = row_valid ? smem.scale[t * kTileRows + row_in_tile] : 0.f;
    const uint32_t taddr_base = (tmem_base + acc.stage * kBlockN) + (static_cast<uint32_t>(q) << 21);
    auto* b_tile = smem.base_tile[bring.stage];

    // Step A: coalesced TMEM load -> packed bf16x2 logit -> stage in b_tile[req][row_in_tile].
#pragma unroll
    for (int32_t ch = 0; ch < Cfg::kNumChunks; ++ch) {
      const int32_t b0 = wg_req_base + ch * Cfg::kChunkReqs;
      int32_t d[2 * Cfg::kChunkReqs];
      tcgen05::ld_32x32b<2 * Cfg::kChunkReqs>(taddr_base + static_cast<uint32_t>(2 * b0), d);
      tcgen05::wait_ld();
      if (ch + 1 == Cfg::kNumChunks) {
        tcgen05::fence_before_thread_sync();
        if (lane_id == 0) {
          ptx_base::mbar_arrive(&smem.mbar_tmem_empty[acc.stage]);
        }
      }

      if (row_valid) {
#pragma unroll
        for (int32_t p = 0; p < Cfg::kChunkReqs / 2; ++p) {
          const int32_t r0 = b0 + 2 * p;
          const int32_t r1 = r0 + 1;
          float lg0, lg1;
          if constexpr (kHasBase) {
            const float base0 = __uint_as_float(static_cast<uint32_t>(b_tile[r0][row_in_tile]) << 16);
            const float base1 = __uint_as_float(static_cast<uint32_t>(b_tile[r1][row_in_tile]) << 16);
            lg0 = fmaf(r_scale, smem.slo[r0] * static_cast<float>(d[4 * p] * 256 + d[4 * p + 1]), base0);
            lg1 = fmaf(r_scale, smem.slo[r1] * static_cast<float>(d[4 * p + 2] * 256 + d[4 * p + 3]), base1);
          } else {
            lg0 = r_scale * (smem.slo[r0] * static_cast<float>(d[4 * p] * 256 + d[4 * p + 1]));
            lg1 = r_scale * (smem.slo[r1] * static_cast<float>(d[4 * p + 2] * 256 + d[4 * p + 3]));
          }
          const uint32_t bf01 = ptx::bf16x2_pack_rn(lg0, lg1);
          b_tile[r0][row_in_tile] = static_cast<uint16_t>(bf01 & 0xFFFFu);
          b_tile[r1][row_in_tile] = static_cast<uint16_t>(bf01 >> 16);
        }
      } else {
#pragma unroll
        for (int32_t c = 0; c < Cfg::kChunkReqs; ++c) {
          b_tile[b0 + c][row_in_tile] = 0xFF80u;
        }
      }
    }

    ptx::bar_sync_named(wg_bar_id, 128u);

    // Load 16-B bf16 runs into registers and fence async proxy before releasing base_tile to TMA.
    uint4 reg_p0[Cfg::kSampItemsPerThread];
    uint4 reg_p1[Cfg::kSampItemsPerThread];
#pragma unroll
    for (int32_t it = 0; it < Cfg::kSampItemsPerThread; ++it) {
      const int32_t req = req_base_t + it * 16;
      if (tid_wg + it * 128 < Cfg::kSampItemsPerWg && req < nb) {
        reg_p0[it] = *reinterpret_cast<const uint4*>(&b_tile[req][off0]);
        reg_p1[it] = *reinterpret_cast<const uint4*>(&b_tile[req][off0 + 32]);
      }
    }

    if constexpr (kHasBase) {
      ptx_base::fence_proxy_async_shared();
      __syncwarp();
      if (lane_id == 0) {
        ptx_base::mbar_arrive(&smem.mbar_base_empty[bring.stage]);
      }
      bring.advance();
    } else {
      ptx::bar_sync_named(wg_bar_id, 128u);
      bring.advance();
    }

    // Step B+C: streaming evict_first 16-B corrected stores and merged 16-row sampling reduction.
    const int32_t r = tile_row_base + off0;
    const bool r0_valid = r < valid_rows;
    const bool r1_valid = (r + 32) < valid_rows;
    if ((Cfg::kSampItemsPerThread == 2 || (t & 1) == 0) && req_base_t < nb) {
      rng_shared = philox(
          make_uint4(
              static_cast<uint32_t>(r >> 3),
              static_cast<uint32_t>(k) | (static_cast<uint32_t>(req_base_t) << 8),
              round_lo,
              round_hi),
          philox_key);
    }
#pragma unroll
    for (int32_t it = 0; it < Cfg::kSampItemsPerThread; ++it) {
      const int32_t req = req_base_t + it * 16;
      if (tid_wg + it * 128 >= Cfg::kSampItemsPerWg || req >= nb) {
        continue;
      }
      const uint4 p0 = reg_p0[it];
      const uint4 p1 = reg_p1[it];
      const uint32_t pk[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
      const float inv_t = smem.inv_t[req];

      if (inv_t > 0.f) {
        if (write_corr) {
          const int64_t co = (static_cast<int64_t>(smem.corr_slot[req]) * corr_steps + k + corr_step_offset) * ld + r;
          if (r0_valid) ptx::st_hint_v4(corrected + co, p0, evict_first);
          if (r1_valid) ptx::st_hint_v4(corrected + co + 32, p1, evict_first);
        }
        const float inv_t_log2e = inv_t * 1.4426950408889634f;
        const uint32_t m0 = ptx::bf16x8_max(pk[0], pk[1], pk[2], pk[3]);
        uint32_t m_both = m0;
        if (r1_valid) {
          const uint32_t m1 = ptx::bf16x8_max(pk[4], pk[5], pk[6], pk[7]);
          m_both = ptx::bf16x2_max(m0, m1);
        }
        const float m = __uint_as_float(m_both << 16);
        const float m_scaled = m * inv_t_log2e;
        if (r0_valid && isfinite(m_scaled)) {
          float mass = 0.f;
#pragma unroll
          for (int32_t i = 0; i < 4; ++i) {
            mass += ptx::ex2_approx_ftz(fmaf(__uint_as_float(pk[i] << 16), inv_t_log2e, -m_scaled));
            mass += ptx::ex2_approx_ftz(fmaf(__uint_as_float(pk[i] & 0xFFFF0000u), inv_t_log2e, -m_scaled));
          }
          if (r1_valid) {
#pragma unroll
            for (int32_t i = 4; i < 8; ++i) {
              mass += ptx::ex2_approx_ftz(fmaf(__uint_as_float(pk[i] << 16), inv_t_log2e, -m_scaled));
              mass += ptx::ex2_approx_ftz(fmaf(__uint_as_float(pk[i] & 0xFFFF0000u), inv_t_log2e, -m_scaled));
            }
          }
          if (has_q_stats && mass > 0.f) {
            merge_mz_log2(cur_m[it], cur_z[it], m_scaled, mass);
          }
          const bool use_hi = (Cfg::kSampItemsPerThread == 2) ? (it == 1) : ((t & 1) == 1);
          const uint32_t rx = use_hi ? rng_shared.z : rng_shared.x;
          const uint32_t ry = use_hi ? rng_shared.w : rng_shared.y;
          const float key_v = m_scaled + ptx_base::lg2_approx_ftz(mass) + gumbel2_fast(ry);
          if (key_v > cur_v[it]) {
            const float target = uniform_23bit(rx) * mass;
            float cum = 0.f;
            const int32_t last_i = r1_valid ? 15 : 7;
            int32_t pick = last_i;
#pragma unroll
            for (int32_t i = 0; i < 4; ++i) {
              cum += ptx::ex2_approx_ftz(fmaf(__uint_as_float(pk[i] << 16), inv_t_log2e, -m_scaled));
              if (pick == last_i && target < cum) pick = 2 * i;
              cum += ptx::ex2_approx_ftz(fmaf(__uint_as_float(pk[i] & 0xFFFF0000u), inv_t_log2e, -m_scaled));
              if (pick == last_i && target < cum) pick = 2 * i + 1;
            }
            if (r1_valid) {
#pragma unroll
              for (int32_t i = 4; i < 8; ++i) {
                cum += ptx::ex2_approx_ftz(fmaf(__uint_as_float(pk[i] << 16), inv_t_log2e, -m_scaled));
                if (pick == last_i && target < cum) pick = 2 * i;
                if (i < 7) {
                  cum += ptx::ex2_approx_ftz(fmaf(__uint_as_float(pk[i] & 0xFFFF0000u), inv_t_log2e, -m_scaled));
                  if (pick == last_i && target < cum) pick = 2 * i + 1;
                }
              }
            }
            cur_v[it] = key_v;
            cur_r[it] = r + ((pick >= 8) ? (32 + pick - 8) : pick);
          }
        }
      } else {
#pragma unroll
        for (int32_t run = 0; run < 2; ++run) {
          const uint32_t* p8 = pk + 4 * run;
          const uint32_t m2 = ptx::bf16x8_max(p8[0], p8[1], p8[2], p8[3]);
          const int32_t row = ptx::bf16x8_first_eq(p8[0], p8[1], p8[2], p8[3], m2);
          const float m = __uint_as_float(m2 << 16);
          if (m > cur_v[it]) {
            cur_v[it] = m;
            cur_r[it] = r + 32 * run + row;
          }
        }
      }
    }
    acc.advance();
  }

  // Finalize once per step across the 8 consecutive lanes belonging to each request.
  const int32_t sub_lane = lane_id & 7;
#pragma unroll
  for (int32_t it = 0; it < Cfg::kSampItemsPerThread; ++it) {
    const int32_t req = req_base_t + it * 16;
    const bool active = (tid_wg + it * 128 < Cfg::kSampItemsPerWg) && (req < nb);
    uint64_t key = (active && cur_r[it] >= 0) ? pack_key(cur_v[it], static_cast<uint32_t>(cur_r[it])) : 0ull;
    key = max(key, __shfl_xor_sync(0xffffffffu, key, 4, 8));
    key = max(key, __shfl_xor_sync(0xffffffffu, key, 2, 8));
    key = max(key, __shfl_xor_sync(0xffffffffu, key, 1, 8));
    float rm = cur_m[it];
    float rz = cur_z[it];
    if (has_q_stats) {
      float om = __shfl_xor_sync(0xffffffffu, rm, 4, 8);
      float oz = __shfl_xor_sync(0xffffffffu, rz, 4, 8);
      merge_mz_log2(rm, rz, om, oz);
      om = __shfl_xor_sync(0xffffffffu, rm, 2, 8);
      oz = __shfl_xor_sync(0xffffffffu, rz, 2, 8);
      merge_mz_log2(rm, rz, om, oz);
      om = __shfl_xor_sync(0xffffffffu, rm, 1, 8);
      oz = __shfl_xor_sync(0xffffffffu, rz, 1, 8);
      merge_mz_log2(rm, rz, om, oz);
    }
    if (sub_lane == 0 && active) {
      smem.cta_best[req] = key;
      if (has_q_stats) {
        smem.cta_m[req] = rm;
        smem.cta_z[req] = rz;
      }
    }
  }
}

template <int32_t kBlockN>
__global__ void __launch_bounds__(Config<kBlockN>::kCtaThreads, 1) markov_walk_sm100_kernel(
    const __grid_constant__ CUtensorMap tmap_w2,
    const __grid_constant__ CUtensorMap tmap_base,
    const float* __restrict__ row_scale,
    const uint32_t* __restrict__ w1f,
    const int64_t* __restrict__ anchor,
    int64_t* __restrict__ tokens,
    bf16_t* __restrict__ corrected,
    const int64_t* __restrict__ corrected_slots,
    float* __restrict__ q_stats,
    float* __restrict__ q_part,
    uint64_t* __restrict__ state,
    const float* __restrict__ temps,
    int32_t nb,
    int32_t num_steps,
    int32_t state_steps,
    int32_t state_batch,
    int32_t ld,
    int32_t corr_steps,
    int32_t corr_step_offset,
    int32_t valid_rows,
    int32_t num_tiles,
    bool has_base,
    uint64_t seed) {
  using Cfg = Config<kBlockN>;
  extern __shared__ __align__(128) uint8_t smem_raw[];
  auto& smem = *reinterpret_cast<DynSmem<kBlockN>*>(smem_raw);

  const int32_t lane_id = threadIdx.x & 31;
  const int32_t warp_id = threadIdx.x >> 5;
  const int32_t row_base = static_cast<int32_t>(blockIdx.x) * num_tiles * kTileRows;
  const int32_t eff_res = min(Cfg::kRes, num_tiles);

  const uint64_t round = ptx::ld_relaxed_u64(state);
  const int32_t set = static_cast<int32_t>(round & 1);
  const int32_t set_words = state_steps * state_batch * kPairWords;
  uint64_t* const pairs = state + 16 + set * set_words;
  const auto pair = [&](int32_t k, int32_t b) { return pairs + kPairWords * (k * state_batch + b); };

  if (blockIdx.x == 0) {
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < state_steps * state_batch * 2; i += Cfg::kCtaThreads) {
      ptx::st_relaxed_u64(state + 16 + (set ^ 1) * set_words + (i >> 1) * kPairWords + (i & 1), 0);
    }
  }

  if (warp_id == Cfg::kWarpMma) {
    tcgen05::alloc(&smem.tmem_addr, Cfg::kTmemCols);
    tcgen05::relinquish_alloc_permit();
  }

  if (threadIdx.x == 0) {
    ptx_base::mbar_init(&smem.mbar_scale, 1);
    if constexpr (Cfg::kRes > 0) {
      for (int32_t r = 0; r < Cfg::kRes; ++r) {
        ptx_base::mbar_init(&smem.res.mbar[r], 1);
      }
    }
    for (int32_t s = 0; s < Cfg::kRing; ++s) {
      ptx_base::mbar_init(&smem.mbar_ring_full[s], 1);
      ptx_base::mbar_init(&smem.mbar_ring_empty[s], 1);
    }
    for (int32_t bb = 0; bb < kBaseBufs; ++bb) {
      ptx_base::mbar_init(&smem.mbar_base_full[bb], 1);
      ptx_base::mbar_init(&smem.mbar_base_empty[bb], Cfg::kEpiWarps);
    }
    ptx_base::mbar_init(&smem.mbar_u_ready, Cfg::kEpiWarps);
    for (int32_t tb = 0; tb < kTmemBufs; ++tb) {
      ptx_base::mbar_init(&smem.mbar_tmem_full[tb], 1);
      ptx_base::mbar_init(&smem.mbar_tmem_empty[tb], Cfg::kEpiWarps);
    }
    ptx::fence_mbarrier_init();
  }
  __syncthreads();

  bool thread_has_sampling = false;
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < nb; i += Cfg::kCtaThreads) {
    smem.token[i] = clamp_row(anchor[i], valid_rows);
    const float inv_t = inv_temperature(temps[i]);
    smem.inv_t[i] = inv_t;
    if (inv_t > 0.f) {
      thread_has_sampling = true;
    }
    smem.corr_slot[i] = corrected_slots != nullptr ? static_cast<int32_t>(corrected_slots[i]) : i;
  }
  const bool has_sampling = __syncthreads_or(thread_has_sampling) != 0;
  const uint32_t tmem_base = smem.tmem_addr;
  const uint64_t evict_first = ptx::create_policy_evict_first();
  const uint64_t evict_last = ptx::create_policy_evict_last();

  if (warp_id == Cfg::kWarpTmaW2) {
    if (device::warp::elect_one_lane()) {
      const int32_t cta_valid_rows = max(0, min(num_tiles * kTileRows, valid_rows - row_base));
      const uint32_t scale_bytes = static_cast<uint32_t>(cta_valid_rows) * sizeof(float);
      if (scale_bytes > 0u) {
        ptx_base::mbar_arrive_expect_tx(&smem.mbar_scale, scale_bytes);
        ptx::cp_async_bulk_g2s(smem.scale, row_scale + row_base, scale_bytes, &smem.mbar_scale, evict_first);
      } else {
        ptx_base::mbar_arrive(&smem.mbar_scale);
      }

      if constexpr (Cfg::kRes > 0) {
        for (int32_t t = 0; t < eff_res; ++t) {
          const int32_t y = row_base + t * kTileRows;
          uint64_t* bar = &smem.res.mbar[t];
          const uint32_t dst = ptx_base::to_shared(smem.res.data[t]);
          ptx_base::mbar_arrive_expect_tx(bar, kTileBytes);
          ptx::tma_load_2d_hint(dst, &tmap_w2, 0, y, bar, evict_first);
          ptx::tma_load_2d_hint(dst + kTileHalfBytes, &tmap_w2, kHalfRank, y, bar, evict_first);
        }
      }

      Ring<Cfg::kRing> ring;
      for (int32_t k = 0; k < num_steps; ++k) {
        const uint64_t pol = (k + 1 < num_steps) ? evict_last : evict_first;
        for (int32_t t = eff_res; t < num_tiles; ++t) {
          ptx::mbar_wait(&smem.mbar_ring_empty[ring.stage], ring.phase ^ 1u);
          const int32_t y = row_base + t * kTileRows;
          uint64_t* bar = &smem.mbar_ring_full[ring.stage];
          const uint32_t dst = ptx_base::to_shared(smem.ring[ring.stage]);
          ptx_base::mbar_arrive_expect_tx(bar, kTileBytes);
          ptx::tma_load_2d_hint(dst, &tmap_w2, 0, y, bar, pol);
          ptx::tma_load_2d_hint(dst + kTileHalfBytes, &tmap_w2, kHalfRank, y, bar, pol);
          ring.advance();
        }
      }
    }
  } else if (warp_id == Cfg::kWarpTmaBase) {
    if (has_base && device::warp::elect_one_lane()) {
      const uint32_t base_tx = static_cast<uint32_t>(nb) * kTileRows * sizeof(uint16_t);
      Ring<kBaseBufs> bring;
      for (int32_t k = 0; k < num_steps; ++k) {
        for (int32_t t = 0; t < num_tiles; ++t) {
          ptx::mbar_wait(&smem.mbar_base_empty[bring.stage], bring.phase ^ 1u);
          const int32_t tile_row = row_base + t * kTileRows;
          uint64_t* bar = &smem.mbar_base_full[bring.stage];
          if (tile_row < valid_rows) {
            ptx_base::mbar_arrive_expect_tx(bar, base_tx);
            ptx::tma_load_3d_hint(
                ptx_base::to_shared(smem.base_tile[bring.stage]), &tmap_base, tile_row, k, 0, bar, evict_first);
          } else {
            ptx_base::mbar_arrive(bar);
          }
          bring.advance();
        }
      }
    }
  } else if (warp_id == Cfg::kWarpMma) {
    Ring<Cfg::kRing> ring;
    Ring<kTmemBufs> acc;
    const tcgen05::InstrDesc idesc = ptx::make_instr_desc_i8<kTileRows, kBlockN>();
    const auto u_desc0 = tcgen05::make_desc_kmajor_sw128(smem.u[0]);
    const auto u_desc1 = tcgen05::make_desc_kmajor_sw128(smem.u[1]);

    for (int32_t k = 0; k < num_steps; ++k) {
      ptx::mbar_wait(&smem.mbar_u_ready, static_cast<uint32_t>(k & 1));
      tcgen05::fence_after_thread_sync();

      for (int32_t t = 0; t < num_tiles; ++t) {
        ptx::mbar_wait(&smem.mbar_tmem_empty[acc.stage], acc.phase ^ 1u);
        const uint8_t* w2_tile = nullptr;
        const bool streamed = t >= eff_res;
        if (streamed) {
          ptx::mbar_wait(&smem.mbar_ring_full[ring.stage], ring.phase);
          w2_tile = smem.ring[ring.stage];
        } else {
          if constexpr (Cfg::kRes > 0) {
            if (k == 0) {
              ptx::mbar_wait(&smem.res.mbar[t], 0u);
            }
            w2_tile = smem.res.data[t];
          }
        }
        tcgen05::fence_after_thread_sync();
        if (device::warp::elect_one_lane()) {
          const uint32_t taddr_d = tmem_base + acc.stage * kBlockN;
          const auto a_desc0 = tcgen05::make_desc_kmajor_sw128(w2_tile);
          const auto a_desc1 = tcgen05::make_desc_kmajor_sw128(w2_tile + kTileHalfBytes);
#pragma unroll
          for (uint32_t kk = 0; kk < 4u; ++kk) {
            ptx::mma_i8_ss(
                taddr_d,
                a_desc0.advance_bytes(kk * 32u).bits,
                u_desc0.advance_bytes(kk * 32u).bits,
                idesc.bits,
                kk != 0u ? 1u : 0u);
          }
#pragma unroll
          for (uint32_t kk = 0; kk < 4u; ++kk) {
            ptx::mma_i8_ss(
                taddr_d, a_desc1.advance_bytes(kk * 32u).bits, u_desc1.advance_bytes(kk * 32u).bits, idesc.bits, 1u);
          }
          if (streamed) {
            tcgen05::commit(&smem.mbar_ring_empty[ring.stage]);
          }
          tcgen05::commit(&smem.mbar_tmem_full[acc.stage]);
        }
        if (streamed) {
          ring.advance();
        }
        acc.advance();
      }
    }
  } else {
    const int32_t ewg = warp_id >> 2;
    const int32_t q = warp_id & 3;
    const int32_t wg_req_base = ewg * Cfg::kReqPerWg;
    const auto philox_key = make_uint2(static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
    const uint32_t round_lo = static_cast<uint32_t>(round);
    const uint32_t round_hi = static_cast<uint32_t>(round >> 32);
    const bool has_q_stats = q_stats != nullptr;

    ptx::mbar_wait(&smem.mbar_scale, 0u);
    Ring<kTmemBufs> acc;
    Ring<kBaseBufs> bring;

    for (int32_t k = 0; k < num_steps; ++k) {
      gather_u_step<kBlockN>(smem, w1f, nb, warp_id, lane_id, k == 0);
      ptx_base::fence_proxy_async_shared();
      __syncwarp();
      if (lane_id == 0) {
        ptx_base::mbar_arrive(&smem.mbar_u_ready);
      }

      if (!has_sampling) {
        if (has_base) {
          run_greedy_tiles<kBlockN, true>(
              smem, acc, bring, tmem_base, row_base, valid_rows, num_tiles, wg_req_base, nb, q, lane_id);
        } else {
          run_greedy_tiles<kBlockN, false>(
              smem, acc, bring, tmem_base, row_base, valid_rows, num_tiles, wg_req_base, nb, q, lane_id);
        }
      } else {
        if (has_base) {
          run_sampling_tiles<kBlockN, true>(
              smem,
              acc,
              bring,
              tmem_base,
              row_base,
              valid_rows,
              num_tiles,
              k,
              ewg,
              q,
              lane_id,
              wg_req_base,
              nb,
              round_lo,
              round_hi,
              philox_key,
              corrected,
              corr_steps,
              corr_step_offset,
              ld,
              evict_first,
              has_q_stats);
        } else {
          run_sampling_tiles<kBlockN, false>(
              smem,
              acc,
              bring,
              tmem_base,
              row_base,
              valid_rows,
              num_tiles,
              k,
              ewg,
              q,
              lane_id,
              wg_req_base,
              nb,
              round_lo,
              round_hi,
              philox_key,
              corrected,
              corr_steps,
              corr_step_offset,
              ld,
              evict_first,
              has_q_stats);
        }
      }

      ptx::bar_sync_named(1u, Cfg::kEpiThreads);
      if (static_cast<int32_t>(threadIdx.x) < nb) {
        const int32_t bq = static_cast<int32_t>(threadIdx.x);
        uint64_t best = 0ull;
        if (!has_sampling) {
#pragma unroll
          for (int32_t rq = 0; rq < 4; ++rq) {
            best = max(best, smem.warp_best[rq][bq]);
          }
        } else {
          best = smem.cta_best[bq];
          if (has_q_stats && smem.inv_t[bq] > 0.f) {
            const size_t qp_idx = (static_cast<size_t>(k * state_batch + bq) * gridDim.x + blockIdx.x) * 2;
            q_part[qp_idx] = smem.cta_m[bq];
            q_part[qp_idx + 1] = smem.cta_z[bq];
          }
        }
        ptx::red_relaxed_max_u64(pair(k, bq), best);
      }
      ptx::bar_sync_named(1u, Cfg::kEpiThreads);
      if (threadIdx.x == 0) {
        ptx::red_release_add_u64(pair(k, 0) + 1, 1);
        const uint64_t num_ctas = gridDim.x;
        while (ptx::ld_acquire_u64(pair(k, 0) + 1) < num_ctas) {
        }
      }
      ptx::bar_sync_named(1u, Cfg::kEpiThreads);
      if (static_cast<int32_t>(threadIdx.x) < nb) {
        const int32_t bq = static_cast<int32_t>(threadIdx.x);
        const uint64_t key = ptx::ld_relaxed_u64(pair(k, bq));
        const uint32_t token = key != 0ull ? key_row(key) : 0u;
        smem.token[bq] = token;
        if (blockIdx.x == 0) {
          tokens[static_cast<size_t>(bq) * num_steps + k] = token;
          if (k + 1 < num_steps) {
            const uint32_t* src = w1f + static_cast<size_t>(token) * kURowWords;
#pragma unroll
            for (int32_t line = 0; line < 5; ++line) {
              ptx::prefetch_l2_evict_last(src + line * 32);
            }
          }
        }
      }
      ptx::bar_sync_named(1u, Cfg::kEpiThreads);
    }
  }

  __syncthreads();
  if (warp_id == Cfg::kWarpMma) {
    tcgen05::fence_after_thread_sync();
    tcgen05::dealloc(tmem_base, Cfg::kTmemCols);
  }

  if (q_stats != nullptr) {
    for (int32_t k = static_cast<int32_t>(blockIdx.x); k < num_steps; k += static_cast<int32_t>(gridDim.x)) {
      for (int32_t bq = warp_id; bq < nb; bq += Cfg::kNumWarps) {
        if (smem.inv_t[bq] > 0.f) {
          float rm = -INFINITY;
          float rz = 0.f;
          const size_t base_qp = static_cast<size_t>(k * state_batch + bq) * gridDim.x;
          for (int32_t c = lane_id; c < static_cast<int32_t>(gridDim.x); c += 32) {
            const size_t qp_idx = (base_qp + static_cast<size_t>(c)) * 2;
            merge_mz_log2(rm, rz, q_part[qp_idx], q_part[qp_idx + 1]);
          }
#pragma unroll
          for (int32_t off = 16; off >= 1; off >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, rm, off);
            const float oz = __shfl_xor_sync(0xffffffffu, rz, off);
            merge_mz_log2(rm, rz, om, oz);
          }
          if (lane_id == 0) {
            const int64_t dst_slot = static_cast<int64_t>(smem.corr_slot[bq]);
            const size_t out_idx = (static_cast<size_t>(dst_slot) * corr_steps + k + corr_step_offset) * 2;
            q_stats[out_idx] = rz > 0.f ? (rm * 0.6931471805599453f) : 0.f;
            q_stats[out_idx + 1] = rz > 0.f ? rz : 1.f;
          }
        }
      }
    }
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    ptx::st_relaxed_u64(state, round + 1);
  }
}

template <int32_t kBlockN>
inline void launch_block_n(
    DLDevice device,
    uint32_t grid,
    const CUtensorMap& tmap_w2,
    const CUtensorMap& tmap_base,
    const float* row_scale,
    const uint32_t* w1f,
    const int64_t* anchor,
    int64_t* tokens,
    bf16_t* corrected,
    const int64_t* corrected_slots,
    float* q_stats,
    float* q_part,
    uint64_t* state,
    const float* temps,
    int32_t nb,
    int32_t num_steps,
    int32_t state_steps,
    int32_t state_batch,
    int32_t ld,
    int32_t corr_steps,
    int32_t corr_step_offset,
    int32_t valid_rows,
    int32_t num_tiles,
    bool has_base,
    uint64_t seed) {
  using namespace host;
  using Cfg = Config<kBlockN>;
  constexpr std::size_t kSmem = sizeof(DynSmem<kBlockN>);
  static_assert(kSmem <= kSmemBudget, "SM100 markov walk smem exceeds 227 KiB");
  constexpr auto kKernel = markov_walk_sm100_kernel<kBlockN>;
  CHECK_HOST(grid <= runtime::get_sm_count(device.device_id)) << "markov walk sm100: more CTAs than SMs";
  runtime::set_max_dynamic_smem_per_device<kKernel>(device, kSmem);
  LaunchKernel(grid, Cfg::kCtaThreads, device, kSmem)
      .enable_cooperative()(
          kKernel,
          tmap_w2,
          tmap_base,
          row_scale,
          w1f,
          anchor,
          tokens,
          corrected,
          corrected_slots,
          q_stats,
          q_part,
          state,
          temps,
          nb,
          num_steps,
          state_steps,
          state_batch,
          ld,
          corr_steps,
          corr_step_offset,
          valid_rows,
          num_tiles,
          has_base,
          seed);
}

inline void walk_sm100(
    tvm::ffi::TensorView w2_sm100,
    tvm::ffi::TensorView row_scale,
    tvm::ffi::TensorView w1f,
    tvm::ffi::Optional<tvm::ffi::TensorView> base,
    tvm::ffi::TensorView anchor,
    tvm::ffi::TensorView tokens,
    tvm::ffi::Optional<tvm::ffi::TensorView> corrected,
    tvm::ffi::Optional<tvm::ffi::TensorView> corrected_slots,
    tvm::ffi::Optional<tvm::ffi::TensorView> q_stats,
    tvm::ffi::Optional<tvm::ffi::TensorView> q_part,
    tvm::ffi::TensorView state,
    tvm::ffi::TensorView temps,
    int64_t num_steps,
    int64_t valid_rows,
    int64_t grid_ctas,
    int64_t tiles_per_cta,
    int64_t seed,
    int64_t corr_step_offset,
    int64_t state_batch) {
  using namespace host;
  auto batch = SymbolicSize{"batch"};
  auto device = SymbolicDevice{};
  const int64_t rows_pad = grid_ctas * tiles_per_cta * kTileRows;
  TensorMatcher({rows_pad, kRank})
      .with_dtype<int8_t>()
      .with_device<kDLCUDA>(device)
      .ensure_alignment(16)
      .verify(w2_sm100);
  TensorMatcher({-1}).with_dtype<float>().with_device(device).ensure_alignment(16).verify(row_scale);
  CHECK_HOST(row_scale.size(0) >= valid_rows) << "markov walk sm100: row_scale shorter than valid_rows";
  TensorMatcher({-1, kURowBytes}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(w1f);
  int64_t base_steps_val = num_steps;
  int64_t ld_val = valid_rows;
  if (base.has_value()) {
    auto base_steps = SymbolicSize{"base_steps"};
    auto ld = SymbolicSize{"ld"};
    TensorMatcher({batch, base_steps, ld})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(base.value());
    base_steps_val = base_steps.unwrap();
    ld_val = ld.unwrap();
  }
  TensorMatcher({batch}).with_dtype<int64_t>().with_device(device).verify(anchor);
  CHECK_HOST(corr_step_offset >= 0) << "markov walk sm100: corr_step_offset must be non-negative";
  int64_t corr_steps = base_steps_val;
  if (corrected.has_value()) {
    auto c_steps = SymbolicSize{"c_steps"};
    auto c_ld = SymbolicSize{"c_ld"};
    if (corrected_slots.has_value()) {
      auto corr_cap = SymbolicSize{"corr_cap"};
      TensorMatcher({corr_cap, c_steps, c_ld})
          .with_dtype<bf16_t>()
          .with_device(device)
          .ensure_alignment(16)
          .verify(corrected.value());
    } else {
      TensorMatcher({batch, c_steps, c_ld})
          .with_dtype<bf16_t>()
          .with_device(device)
          .ensure_alignment(16)
          .verify(corrected.value());
    }
    if (base.has_value()) {
      CHECK_HOST(c_ld.unwrap() == ld_val)
          << "markov walk sm100: corrected stride " << c_ld.unwrap() << " != base stride " << ld_val;
    } else {
      ld_val = c_ld.unwrap();
    }
    corr_steps = c_steps.unwrap();
    CHECK_HOST(corr_step_offset + num_steps <= corr_steps);
  }
  if (corrected_slots.has_value()) {
    TensorMatcher({batch}).with_dtype<int64_t>().with_device(device).verify(corrected_slots.value());
  }
  if (q_stats.has_value()) {
    CHECK_HOST(q_part.has_value()) << "markov walk sm100: q_part is required when q_stats is passed";
    auto qs_cap = SymbolicSize{"qs_cap"};
    auto qs_steps = SymbolicSize{"qs_steps"};
    TensorMatcher({qs_cap, qs_steps, 2}).with_dtype<float>().with_device(device).verify(q_stats.value());
    if (!corrected_slots.has_value()) {
      CHECK_HOST(qs_cap.unwrap() >= batch.unwrap());
    }
    if (!corrected.has_value()) {
      corr_steps = qs_steps.unwrap();
    } else {
      CHECK_HOST(qs_steps.unwrap() == corr_steps);
    }
    CHECK_HOST(corr_step_offset + num_steps <= qs_steps.unwrap());
    TensorMatcher({-1}).with_dtype<float>().with_device(device).verify(q_part.value());
    CHECK_HOST(q_part.value().size(0) >= num_steps * state_batch * grid_ctas * 2);
  }
  TensorMatcher({batch}).with_dtype<float>().with_device(device).verify(temps);
  TensorMatcher({batch.unwrap() * num_steps}).with_dtype<int64_t>().with_device(device).verify(tokens);
  TensorMatcher({-1}).with_dtype<int64_t>().with_device(device).ensure_alignment(128).verify(state);

  const int64_t nb = batch.unwrap();
  CHECK_HOST(1 <= state_batch && state_batch <= kMaxBatch) << "markov walk sm100: state_batch outside [1, 128]";
  CHECK_HOST(1 <= nb && nb <= state_batch) << "markov walk sm100: batch outside [1, state_batch]";
  const int64_t step_words = state_batch * kPairWords;
  const int64_t state_steps = (state.size(0) - 16) / (2 * step_words);
  CHECK_HOST(
      1 <= num_steps && num_steps <= state_steps && state_steps <= kMaxSteps &&
      state.size(0) == 16 + 2 * step_words * state_steps)
      << "markov walk sm100: invalid state size or num_steps";
  CHECK_HOST(1 <= tiles_per_cta && tiles_per_cta <= kMaxTiles) << "markov walk sm100: tiles_per_cta outside [1, 32]";
  CHECK_HOST(base_steps_val >= num_steps);
  CHECK_HOST(valid_rows % 8 == 0 && 8 <= valid_rows && valid_rows <= std::min({ld_val, rows_pad, w1f.size(0)}))
      << "markov walk sm100: invalid valid_rows";
  CHECK_HOST(ld_val % 8 == 0);

  const auto tmap_w2 = tma::make_map(
      w2_sm100.data_ptr(),
      CU_TENSOR_MAP_DATA_TYPE_UINT8,
      {kRank, static_cast<uint64_t>(rows_pad)},
      {kRank},
      {kHalfRank, kTileRows},
      {.swizzle = CU_TENSOR_MAP_SWIZZLE_128B});

  CUtensorMap tmap_base{};
  const bool has_base = base.has_value();
  if (has_base) {
    tmap_base = tma::make_map(
        base.value().data_ptr(),
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        {static_cast<uint64_t>(ld_val), static_cast<uint64_t>(base_steps_val), static_cast<uint64_t>(nb)},
        {static_cast<uint64_t>(ld_val) * sizeof(uint16_t),
         static_cast<uint64_t>(base_steps_val) * static_cast<uint64_t>(ld_val) * sizeof(uint16_t)},
        {static_cast<uint32_t>(kTileRows), 1u, static_cast<uint32_t>(nb)},
        {.swizzle = CU_TENSOR_MAP_SWIZZLE_NONE, .l2_promotion = CU_TENSOR_MAP_L2_PROMOTION_NONE});
  }

  const auto dev = device.unwrap();
  const auto grid = static_cast<uint32_t>(grid_ctas);
  const auto r_scale = static_cast<const float*>(row_scale.data_ptr());
  const auto w1_ptr = static_cast<const uint32_t*>(w1f.data_ptr());
  const auto anc_ptr = static_cast<const int64_t*>(anchor.data_ptr());
  const auto tok_ptr = static_cast<int64_t*>(tokens.data_ptr());
  const auto corr_ptr = corrected.has_value() ? static_cast<bf16_t*>(corrected.value().data_ptr()) : nullptr;
  const auto cslot_ptr =
      corrected_slots.has_value() ? static_cast<const int64_t*>(corrected_slots.value().data_ptr()) : nullptr;
  const auto qs_ptr = q_stats.has_value() ? static_cast<float*>(q_stats.value().data_ptr()) : nullptr;
  const auto qp_ptr = q_part.has_value() ? static_cast<float*>(q_part.value().data_ptr()) : nullptr;
  const auto st_ptr = static_cast<uint64_t*>(state.data_ptr());
  const auto tmp_ptr = static_cast<const float*>(temps.data_ptr());

#define SGL_DISPATCH_MARKOV_SM100(BN)         \
  launch_block_n<BN>(                         \
      dev,                                    \
      grid,                                   \
      tmap_w2,                                \
      tmap_base,                              \
      r_scale,                                \
      w1_ptr,                                 \
      anc_ptr,                                \
      tok_ptr,                                \
      corr_ptr,                               \
      cslot_ptr,                              \
      qs_ptr,                                 \
      qp_ptr,                                 \
      st_ptr,                                 \
      tmp_ptr,                                \
      static_cast<int32_t>(nb),               \
      static_cast<int32_t>(num_steps),        \
      static_cast<int32_t>(state_steps),      \
      static_cast<int32_t>(state_batch),      \
      static_cast<int32_t>(ld_val),           \
      static_cast<int32_t>(corr_steps),       \
      static_cast<int32_t>(corr_step_offset), \
      static_cast<int32_t>(valid_rows),       \
      static_cast<int32_t>(tiles_per_cta),    \
      has_base,                               \
      static_cast<uint64_t>(seed))

  if (nb <= 16) {
    SGL_DISPATCH_MARKOV_SM100(32);
  } else if (nb <= 32) {
    SGL_DISPATCH_MARKOV_SM100(64);
  } else if (nb <= 64) {
    SGL_DISPATCH_MARKOV_SM100(128);
  } else {
    SGL_DISPATCH_MARKOV_SM100(256);
  }
#undef SGL_DISPATCH_MARKOV_SM100
}

}  // namespace sglang::dspark_markov_walk_sm100
