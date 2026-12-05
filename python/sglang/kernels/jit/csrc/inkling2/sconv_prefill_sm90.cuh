// SPDX-License-Identifier: Apache-2.0
// Hopper (SM90) register-shift prefill short convolution (W=4, D=2304, non-dynamic)
// with optional fused finalize_layer residual-add epilogue.
//
// Each 288-thread CTA owns 8 consecutive channels per thread (288 * 8 = 2304 exact,
// 128-bit coalesced uint4 loads/stores, 0 B shared memory) and sweeps M_TILE consecutive
// rows while keeping the 3-row sliding window in registers. Every input row is read
// once from HBM (plus 3 tile-boundary rows per M_TILE) instead of 5x, and EPILOGUE 1/2
// fuses state.finalize_layer bit-for-bit with residual_add / attention + conv.

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_bf16.h>
#include <type_traits>

#if !defined(USE_ROCM) && defined(SGL_CUDA_ARCH) && (SGL_CUDA_ARCH != 900)
#error "sconv_prefill_sm90.cuh requires SM90 (Hopper compute capability 9.0)"
#endif

namespace sglang::inkling2_sconv_prefill_sm90 {

namespace {

constexpr int32_t kD = 2304;
constexpr int32_t kW = 4;
constexpr int32_t kThreads = 288;
constexpr int32_t kElems = 8;

using bf16 = __nv_bfloat16;

SGL_DEVICE float to_f32(float v) {
  return v;
}

SGL_DEVICE float to_f32(bf16 v) {
  return __bfloat162float(v);
}

SGL_DEVICE float round_bf16(float v) {
  return __bfloat162float(__float2bfloat16_rn(v));
}

SGL_DEVICE uint4 ld_bf16x8(bf16 const* ptr) {
  return *reinterpret_cast<uint4 const*>(ptr);
}

SGL_DEVICE void st_bf16x8(bf16* ptr, uint4 v) {
  *reinterpret_cast<uint4*>(ptr) = v;
}

SGL_DEVICE void unpack_bf16x8(uint4 u, float (&f)[kElems]) {
  __nv_bfloat162 const p0 = *reinterpret_cast<__nv_bfloat162 const*>(&u.x);
  __nv_bfloat162 const p1 = *reinterpret_cast<__nv_bfloat162 const*>(&u.y);
  __nv_bfloat162 const p2 = *reinterpret_cast<__nv_bfloat162 const*>(&u.z);
  __nv_bfloat162 const p3 = *reinterpret_cast<__nv_bfloat162 const*>(&u.w);
  float2 const f0 = __bfloat1622float2(p0);
  float2 const f1 = __bfloat1622float2(p1);
  float2 const f2 = __bfloat1622float2(p2);
  float2 const f3 = __bfloat1622float2(p3);
  f[0] = f0.x;
  f[1] = f0.y;
  f[2] = f1.x;
  f[3] = f1.y;
  f[4] = f2.x;
  f[5] = f2.y;
  f[6] = f3.x;
  f[7] = f3.y;
}

SGL_DEVICE uint4 pack_bf16x8(float const (&f)[kElems]) {
  __nv_bfloat162 const p0 = __floats2bfloat162_rn(f[0], f[1]);
  __nv_bfloat162 const p1 = __floats2bfloat162_rn(f[2], f[3]);
  __nv_bfloat162 const p2 = __floats2bfloat162_rn(f[4], f[5]);
  __nv_bfloat162 const p3 = __floats2bfloat162_rn(f[6], f[7]);
  uint4 u;
  u.x = *reinterpret_cast<uint32_t const*>(&p0);
  u.y = *reinterpret_cast<uint32_t const*>(&p1);
  u.z = *reinterpret_cast<uint32_t const*>(&p2);
  u.w = *reinterpret_cast<uint32_t const*>(&p3);
  return u;
}

// Compact history slot: keeps 8 BF16 elements in 4 registers when cache is BF16,
// or 8 FP32 elements when cache is FP32 (0 ULP exact in both cases).
template <typename TC>
struct HistSlot;

template <>
struct HistSlot<bf16> {
  uint4 raw;

  SGL_DEVICE void zero() {
    raw = make_uint4(0u, 0u, 0u, 0u);
  }
  SGL_DEVICE void from_bf16_raw(uint4 u) {
    raw = u;
  }
  SGL_DEVICE void load_cache(bf16 const* p) {
    raw = ld_bf16x8(p);
  }
  SGL_DEVICE float2 pair(int32_t p) const {
    uint32_t const word = (p == 0) ? raw.x : (p == 1) ? raw.y : (p == 2) ? raw.z : raw.w;
    return __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&word));
  }
};

template <>
struct HistSlot<float> {
  float v[kElems];

  SGL_DEVICE void zero() {
#pragma unroll
    for (int32_t i = 0; i < kElems; ++i)
      v[i] = 0.0f;
  }
  SGL_DEVICE void from_bf16_raw(uint4 u) {
    unpack_bf16x8(u, v);
  }
  SGL_DEVICE void load_cache(float const* p) {
    float4 const* p4 = reinterpret_cast<float4 const*>(p);
    float4 const a = p4[0];
    float4 const b = p4[1];
    v[0] = a.x;
    v[1] = a.y;
    v[2] = a.z;
    v[3] = a.w;
    v[4] = b.x;
    v[5] = b.y;
    v[6] = b.z;
    v[7] = b.w;
  }
  SGL_DEVICE float2 pair(int32_t p) const {
    return make_float2(v[2 * p], v[2 * p + 1]);
  }
};

SGL_DEVICE float2 bf16x8_pair(uint4 u, int32_t p) {
  uint32_t const word = (p == 0) ? u.x : (p == 1) ? u.y : (p == 2) ? u.z : u.w;
  return __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&word));
}

struct PrefillParams {
  bf16 const* x;
  int64_t sx;
  void const* weight;
  int64_t sw0;
  int64_t sw1;
  void const* cache;
  int64_t sc0;
  int64_t sc1;
  int64_t const* indices;
  bool const* mask;
  int64_t const* cu;
  int32_t const* seq;
  bf16 const* partial;
  bf16 const* attention;
  bf16* out;
  int32_t n_rows;
  int32_t m_tile;
  float scale;
};

template <typename TC>
SGL_DEVICE HistSlot<TC>
load_lag_value(PrefillParams const& p, int32_t src, int64_t bos, int64_t slot, bool has_cache, int32_t d0) {
  HistSlot<TC> out;
  if (static_cast<int64_t>(src) >= bos) {
    out.from_bf16_raw(ld_bf16x8(p.x + static_cast<int64_t>(src) * p.sx + d0));
  } else {
    int64_t const c_idx = static_cast<int64_t>(src) - bos + (kW - 1);
    if (has_cache && c_idx >= 0 && c_idx < kW - 1) {
      TC const* cp = static_cast<TC const*>(p.cache) + slot * p.sc0 + c_idx * p.sc1 + d0;
      out.load_cache(cp);
    } else {
      out.zero();
    }
  }
  return out;
}

}  // namespace

// EPILOGUE: 0 -> store conv(x); 1 -> store partial + attention + round_bf16(conv(x));
//           2 -> store attention + round_bf16(conv(x)).
template <int EPILOGUE, bool RESIDUAL, typename TW, typename TC>
__global__ void __launch_bounds__(kThreads, std::is_same_v<TC, bf16> ? 4 : 3)
    sconv_prefill_sm90_kernel(PrefillParams p) {
  int32_t const r0 = static_cast<int32_t>(blockIdx.x) * p.m_tile;
  if (r0 >= p.n_rows) return;
  int32_t const r_end = (r0 + p.m_tile < p.n_rows) ? (r0 + p.m_tile) : p.n_rows;
  int32_t const tid = static_cast<int32_t>(threadIdx.x);
  int32_t const d0 = tid * kElems;

  // Store static conv weights (rounded to BF16 pairs) in bank-conflict-free smem
  // (18 KB/CTA) so the inner row loop stays spill-free at 4 CTAs/SM.
  __shared__ uint32_t s_w[kW][4][kThreads];
  TW const* w_ptr = static_cast<TW const*>(p.weight);
#pragma unroll
  for (int32_t tap = 0; tap < kW; ++tap) {
#pragma unroll
    for (int32_t pr = 0; pr < 4; ++pr) {
      float const w0 = round_bf16(to_f32(__ldg(w_ptr + static_cast<int64_t>(d0 + 2 * pr) * p.sw0 + tap * p.sw1)));
      float const w1 = round_bf16(to_f32(__ldg(w_ptr + static_cast<int64_t>(d0 + 2 * pr + 1) * p.sw0 + tap * p.sw1)));
      __nv_bfloat162 const packed = __floats2bfloat162_rn(w0, w1);
      s_w[tap][pr][tid] = *reinterpret_cast<uint32_t const*>(&packed);
    }
  }

  device::PDLWaitPrimary<true>();
  device::PDLTriggerSecondary<true>();

  HistSlot<TC> h3{};
  HistSlot<TC> h2{};
  HistSlot<TC> h1{};
  int32_t prev_seq = -1;

#pragma unroll 1
  for (int32_t r = r0; r < r_end; ++r) {
    int32_t const seq = p.seq[r];
    int64_t const bos = p.cu[seq];
    bool const shift_ok = (r > r0) && (seq == prev_seq) && (static_cast<int64_t>(r) > bos);

    uint4 const cur_raw = ld_bf16x8(p.x + static_cast<int64_t>(r) * p.sx + d0);
    HistSlot<TC> tap3_slot;
    if (!shift_ok) {
      int64_t const slot = p.indices[seq];
      bool const has_cache = p.mask[seq] && (slot > 0);
      h3 = load_lag_value<TC>(p, r - 3, bos, slot, has_cache, d0);
      h2 = load_lag_value<TC>(p, r - 2, bos, slot, has_cache, d0);
      h1 = load_lag_value<TC>(p, r - 1, bos, slot, has_cache, d0);
      if (static_cast<int64_t>(r) >= bos) {
        tap3_slot.from_bf16_raw(cur_raw);
      } else {
        tap3_slot = load_lag_value<TC>(p, r, bos, slot, has_cache, d0);
      }
    } else {
      tap3_slot.from_bf16_raw(cur_raw);
    }

    int64_t const out_off = static_cast<int64_t>(r) * kD + d0;
    uint4 attn_raw{};
    uint4 part_raw{};
    if constexpr (EPILOGUE == 1) {
      part_raw = ld_bf16x8(p.partial + out_off);
      attn_raw = ld_bf16x8(p.attention + out_off);
    } else if constexpr (EPILOGUE == 2) {
      attn_raw = ld_bf16x8(p.attention + out_off);
    }

    auto load_w_pair = [&](int32_t tap, int32_t pr) -> float2 {
      uint32_t const word = s_w[tap][pr][tid];
      return __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&word));
    };

    // Compute 2 elements at a time (4 pairs = 8 elements) to keep live register count minimal.
    uint32_t out_words[4];
#pragma unroll
    for (int32_t pr = 0; pr < 4; ++pr) {
      float2 const v0 = h3.pair(pr);
      float2 const w0 = load_w_pair(0, pr);
      float a0 = __fmaf_rn(v0.x, w0.x, 0.0f);
      float a1 = __fmaf_rn(v0.y, w0.y, 0.0f);

      float2 const v1 = h2.pair(pr);
      float2 const w1 = load_w_pair(1, pr);
      a0 = __fmaf_rn(v1.x, w1.x, a0);
      a1 = __fmaf_rn(v1.y, w1.y, a1);

      float2 const v2 = h1.pair(pr);
      float2 const w2 = load_w_pair(2, pr);
      a0 = __fmaf_rn(v2.x, w2.x, a0);
      a1 = __fmaf_rn(v2.y, w2.y, a1);

      float2 const v3 = tap3_slot.pair(pr);
      float2 const w3 = load_w_pair(3, pr);
      a0 = __fmaf_rn(v3.x, w3.x, a0);
      a1 = __fmaf_rn(v3.y, w3.y, a1);

      if constexpr (RESIDUAL) {
        float2 const c = bf16x8_pair(cur_raw, pr);
        a0 = __fadd_rn(a0, c.x);
        a1 = __fadd_rn(a1, c.y);
      }
      a0 = __fmul_rn(a0, p.scale);
      a1 = __fmul_rn(a1, p.scale);

      float y0 = a0;
      float y1 = a1;
      if constexpr (EPILOGUE == 1) {
        float2 const pf = bf16x8_pair(part_raw, pr);
        float2 const af = bf16x8_pair(attn_raw, pr);
        y0 = __fadd_rn(__fadd_rn(__fadd_rn(0.0f, pf.x), af.x), round_bf16(a0));
        y1 = __fadd_rn(__fadd_rn(__fadd_rn(0.0f, pf.y), af.y), round_bf16(a1));
      } else if constexpr (EPILOGUE == 2) {
        float2 const af = bf16x8_pair(attn_raw, pr);
        y0 = __fadd_rn(af.x, round_bf16(a0));
        y1 = __fadd_rn(af.y, round_bf16(a1));
      }
      __nv_bfloat162 const packed = __floats2bfloat162_rn(y0, y1);
      out_words[pr] = *reinterpret_cast<uint32_t const*>(&packed);
    }
    st_bf16x8(p.out + out_off, make_uint4(out_words[0], out_words[1], out_words[2], out_words[3]));

    // Advance sliding window for the next row in the tile.
    h3 = h2;
    h2 = h1;
    h1.from_bf16_raw(cur_raw);
    prev_seq = seq;
  }
}

template <int EPILOGUE, bool RESIDUAL, typename TW, typename TC>
void run(
    tvm::ffi::TensorView x,
    int64_t rows,
    int64_t sx,
    int64_t weight,
    int64_t sw0,
    int64_t sw1,
    int64_t cache,
    int64_t sc0,
    int64_t sc1,
    int64_t indices,
    int64_t mask,
    int64_t cu,
    int64_t seq,
    int64_t partial,
    int64_t attention,
    int64_t out,
    double scale) {
  if (rows == 0) return;
  host::RuntimeCheck(x.size(1) == kD, "sconv_prefill_sm90 requires width == 2304");
  host::RuntimeCheck(sx % kElems == 0, "sconv_prefill_sm90 requires 8-element row alignment");
  int32_t const n_rows = static_cast<int32_t>(rows);
  int32_t const m_tile = (n_rows >= 4096) ? 32 : 16;
  PrefillParams p{
      static_cast<bf16 const*>(x.data_ptr()),
      sx,
      reinterpret_cast<void const*>(weight),
      sw0,
      sw1,
      reinterpret_cast<void const*>(cache),
      sc0,
      sc1,
      reinterpret_cast<int64_t const*>(indices),
      reinterpret_cast<bool const*>(mask),
      reinterpret_cast<int64_t const*>(cu),
      reinterpret_cast<int32_t const*>(seq),
      reinterpret_cast<bf16 const*>(partial),
      reinterpret_cast<bf16 const*>(attention),
      reinterpret_cast<bf16*>(out),
      n_rows,
      m_tile,
      static_cast<float>(scale),
  };
  uint32_t const grid_x = static_cast<uint32_t>((n_rows + m_tile - 1) / m_tile);
  host::LaunchKernel(dim3(grid_x, 1u, 1u), kThreads, x.device())
      .enable_pdl(true)(sconv_prefill_sm90_kernel<EPILOGUE, RESIDUAL, TW, TC>, p);
}

}  // namespace sglang::inkling2_sconv_prefill_sm90
