// Device helpers shared by the fp32 and bf16 candidate top-k kernels.
#pragma once

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <climits>
#include <cstdint>

namespace sglang {

namespace topk_cands {

// `v + shfl_down(v, kDelta)` where the source lane exists, `v` otherwise: the shuffle's in-range
// predicate guards the add (no lane compare and select).
template <uint32_t kDelta>
SGL_DEVICE uint32_t shfl_down_add(uint32_t v) {
  asm("{\n .reg .pred p;\n .reg .b32 t;\n shfl.sync.down.b32 t|p, %0, %1, 31, -1;\n @p add.u32 %0, %0, t;\n}"
      : "+r"(v)
      : "n"(kDelta));
  return v;
}

// Inclusive warp suffix sum: lane L gets the sum over lanes >= L.
SGL_DEVICE uint32_t suffix_sum(uint32_t v) {
  return shfl_down_add<16>(shfl_down_add<8>(shfl_down_add<4>(shfl_down_add<2>(shfl_down_add<1>(v)))));
}

// `v + shfl_up(v, kDelta)` where the source lane exists, `v` otherwise (see shfl_down_add).
template <uint32_t kDelta>
SGL_DEVICE uint32_t shfl_up_add(uint32_t v) {
  asm("{\n .reg .pred p;\n .reg .b32 t;\n shfl.sync.up.b32 t|p, %0, %1, 0, -1;\n @p add.u32 %0, %0, t;\n}"
      : "+r"(v)
      : "n"(kDelta));
  return v;
}

// Inclusive warp prefix sum: lane L gets the sum over lanes <= L.
SGL_DEVICE uint32_t prefix_sum(uint32_t v) {
  return shfl_up_add<16>(shfl_up_add<8>(shfl_up_add<4>(shfl_up_add<2>(shfl_up_add<1>(v)))));
}

// Warp-aggregated range reservation: every lane's `cnt` (packed counts) gets its exclusive
// prefix on top of one shared atomic per warp. Slots land in arrival order.
SGL_DEVICE uint32_t warp_reserve(uint32_t cnt, uint32_t* counter, uint32_t lane_id) {
  const uint32_t inc = prefix_sum(cnt);
  uint32_t base = 0;
  if (lane_id == device::kWarpThreads - 1) base = atomicAdd(counter, inc);
  base = __shfl_sync(device::warp::kFullMask, base, device::kWarpThreads - 1);
  return base + inc - cnt;
}

// Order-preserving 32-bit key for fp32 (higher score -> higher unsigned key).
// `kCanonicalZero`: fold -0.0f into +0.0f so signed zeros tie cleanly by key index.
// `kHandleNaN`: map NaN to 0 (below -inf = 0x007FFFFF) so NaNs never outrank finite scores.
template <bool kCanonicalZero = false, bool kHandleNaN = false>
SGL_DEVICE uint32_t fp32_order_key(float v) {
  if constexpr (kHandleNaN) {
    if (!(v == v)) return 0u;
  }
  const uint32_t bits = __float_as_uint(kCanonicalZero ? (v == 0.0f ? 0.0f : v) : v);
  return bits ^ (static_cast<uint32_t>(static_cast<int32_t>(bits) >> 31) | 0x80000000u);
}

// Order-preserving 16-bit key for bf16 raw bits (higher score -> higher unsigned key).
// `kCanonicalZero`: fold -0.0 (0x8000) into +0.0 (0x0000).
// `kHandleNaN`: map NaN ((raw & 0x7FFF) > 0x7F80) to 0 (below -inf = 0x007F).
template <bool kCanonicalZero = false, bool kHandleNaN = false>
SGL_DEVICE uint32_t bf16_order_key(uint32_t raw) {
  if constexpr (kHandleNaN) {
    if ((raw & 0x7FFFu) > 0x7F80u) return 0u;
  }
  if constexpr (kCanonicalZero) {
    if (raw == 0x8000u) raw = 0u;
  }
  return raw ^ ((raw & 0x8000u) ? 0xFFFFu : 0x8000u);
}

// Register-blocked warp bitonic sort of `kTopK` signed int32s in `ids`, writing the ascending
// result (+ `off`) directly to `out`. Each warp sorts its `kWarpElems = kTopK / 8` slice in
// registers (`kElems` consecutive values per thread), reducing SMEM merge passes to 6
// (`j >= kWarpElems`, vectorized) and barriers to 9.
// When `kPadInvalid` is true, `INT_MAX` padding entries are mapped to `-1` on store.
template <uint32_t kTopK, uint32_t kBlockSize, bool kPadInvalid = false>
SGL_DEVICE void sort_and_store_selected_ids(int32_t* ids, int32_t* out, int32_t off, uint32_t tx, uint32_t lane_id) {
  constexpr uint32_t kElems = kTopK / kBlockSize;
  constexpr uint32_t kVec = kElems / 2;
  constexpr uint32_t kWarpElems = kElems * device::kWarpThreads;
  static_assert(kBlockSize == 256 && (kElems == 2 || kElems == 4 || kElems == 8));

  int32_t r[kElems];
  const auto load_r = [&]() {
    if constexpr (kElems == 2) {
      device::AlignedVector<int32_t, 2> v;
      v.load(ids, tx);
      r[0] = v[0], r[1] = v[1];
    } else if constexpr (kElems == 4) {
      device::AlignedVector<int32_t, 4> v;
      v.load(ids, tx);
#pragma unroll
      for (uint32_t e = 0; e < 4; ++e) {
        r[e] = v[e];
      }
    } else {
      device::AlignedVector<int32_t, 4> v0, v1;
      v0.load(ids, 2 * tx);
      v1.load(ids, 2 * tx + 1);
#pragma unroll
      for (uint32_t e = 0; e < 4; ++e) {
        r[e] = v0[e];
        r[e + 4] = v1[e];
      }
    }
  };
  const auto out_val = [&](int32_t v) -> int32_t {
    if constexpr (kPadInvalid) {
      return v == INT_MAX ? -1 : v + off;
    } else {
      return v + off;
    }
  };
  const auto store_r = [&](int32_t* dst, bool to_out) {
    if constexpr (kElems == 2) {
      device::AlignedVector<int32_t, 2> v;
      v[0] = to_out ? out_val(r[0]) : r[0];
      v[1] = to_out ? out_val(r[1]) : r[1];
      v.store(dst, tx);
    } else if constexpr (kElems == 4) {
      device::AlignedVector<int32_t, 4> v;
#pragma unroll
      for (uint32_t e = 0; e < 4; ++e) {
        v[e] = to_out ? out_val(r[e]) : r[e];
      }
      v.store(dst, tx);
    } else {
      device::AlignedVector<int32_t, 4> v0, v1;
#pragma unroll
      for (uint32_t e = 0; e < 4; ++e) {
        v0[e] = to_out ? out_val(r[e]) : r[e];
        v1[e] = to_out ? out_val(r[e + 4]) : r[e + 4];
      }
      v0.store(dst, 2 * tx);
      v1.store(dst, 2 * tx + 1);
    }
  };
  // Predicated compare-swap lowers to 2 IMNMX instructions (0 SEL) on SM100.
  const auto cas = [&](int32_t& a, int32_t& b, bool asc) {
    const int32_t x = a, y = b;
    a = asc ? min(x, y) : max(x, y);
    b = asc ? max(x, y) : min(x, y);
  };
  const auto local_merge = [&](bool asc) {
    if constexpr (kElems == 8) {
#pragma unroll
      for (uint32_t e = 0; e < 4; ++e) {
        cas(r[e], r[e + 4], asc);
      }
    }
    if constexpr (kElems >= 4) {
#pragma unroll
      for (uint32_t e = 0; e < kElems; e += 4) {
        cas(r[e], r[e + 2], asc);
        cas(r[e + 1], r[e + 3], asc);
      }
    }
#pragma unroll
    for (uint32_t e = 0; e < kElems; e += 2) {
      cas(r[e], r[e + 1], asc);
    }
  };

  // 1. Sort each warp's kWarpElems slice in registers.
  load_r();
  {
    const bool asc0 = (tx & 1u) == 0;
    if constexpr (kElems == 2) {
      cas(r[0], r[1], asc0);
    } else if constexpr (kElems == 4) {
      cas(r[0], r[1], asc0);
      cas(r[2], r[3], asc0);
      cas(r[0], r[2], asc0);
      cas(r[1], r[3], asc0);
      cas(r[1], r[2], asc0);
    } else {
      // Optimal 19-comparator 8-element sorting network (vs 24 for bitonic).
      cas(r[0], r[1], asc0);
      cas(r[2], r[3], asc0);
      cas(r[4], r[5], asc0);
      cas(r[6], r[7], asc0);
      cas(r[0], r[2], asc0);
      cas(r[1], r[3], asc0);
      cas(r[4], r[6], asc0);
      cas(r[5], r[7], asc0);
      cas(r[1], r[2], asc0);
      cas(r[5], r[6], asc0);
      cas(r[0], r[4], asc0);
      cas(r[1], r[5], asc0);
      cas(r[2], r[6], asc0);
      cas(r[3], r[7], asc0);
      cas(r[2], r[4], asc0);
      cas(r[3], r[5], asc0);
      cas(r[1], r[2], asc0);
      cas(r[3], r[4], asc0);
      cas(r[5], r[6], asc0);
    }
  }
#pragma unroll
  for (uint32_t d = 1; d <= 16; d <<= 1) {
    const bool asc = (tx & (2u * d)) == 0;
#pragma unroll
    for (uint32_t delta = d; delta > 0; delta >>= 1) {
      const bool want_min = ((lane_id & delta) == 0) == asc;
#pragma unroll
      for (uint32_t e = 0; e < kElems; ++e) {
        const int32_t p = __shfl_xor_sync(device::warp::kFullMask, r[e], delta);
        r[e] = want_min ? min(r[e], p) : max(r[e], p);
      }
    }
    local_merge(asc);
  }
  store_r(ids, false);
  __syncthreads();

  // 2. Merge the 8 sorted warp slices: 6 unrolled vectorized SMEM passes + 3 warp-register merges.
#pragma unroll
  for (uint32_t stage = 1; stage <= 3; ++stage) {
    const uint32_t k = kWarpElems << stage;
    const uint32_t k_vec = k / kVec;
#pragma unroll
    for (uint32_t j_vec = k_vec >> 1; j_vec >= 64u; j_vec >>= 1) {
      const uint32_t lo = tx & (j_vec - 1u);
      const uint32_t i_vec = ((tx - lo) << 1) | lo;
      const uint32_t partner_vec = i_vec | j_vec;
      const bool asc = (stage == 3) || ((i_vec & k_vec) == 0);
      device::AlignedVector<int32_t, kVec> a, b;
      a.load(ids, i_vec);
      b.load(ids, partner_vec);
#pragma unroll
      for (uint32_t e = 0; e < kVec; ++e) {
        cas(a[e], b[e], asc);
      }
      a.store(ids, i_vec);
      b.store(ids, partner_vec);
      __syncthreads();
    }
    load_r();
    const bool asc = (stage == 3) || (((tx * kElems) & k) == 0);
#pragma unroll
    for (uint32_t delta = 16; delta > 0; delta >>= 1) {
      const bool want_min = ((lane_id & delta) == 0) == asc;
#pragma unroll
      for (uint32_t e = 0; e < kElems; ++e) {
        const int32_t p = __shfl_xor_sync(device::warp::kFullMask, r[e], delta);
        r[e] = want_min ? min(r[e], p) : max(r[e], p);
      }
    }
    local_merge(asc);
    if (stage < 3) {
      store_r(ids, false);
      __syncthreads();
    } else {
      store_r(out, true);
    }
  }
}

}  // namespace topk_cands

template <uint32_t N, uint32_t M, typename Fn>
SGL_DEVICE void static_loop(uint32_t id, Fn fn) {
  constexpr uint32_t kNumIters = N / M;
#pragma unroll
  for (uint32_t i = 0; i < kNumIters; ++i) {
    const uint32_t j = i * M + id;
    fn(j);
  }
  if constexpr (N % M != 0) {
    const uint32_t j = kNumIters * M + id;
    if (j < N) fn(j);
  }
}

}  // namespace sglang
