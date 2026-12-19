// SPDX-License-Identifier: Apache-2.0
// Short convolution over decode / MTP verify / small extend rows, equal to the
// Triton _sconv_kernel in inkling2_sconv.py: optional dynamic weights, routed top-k row
// gather, conv cache shift (decode) or per-row conv windows (verify), and the
// residual-update epilogues.

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_bf16.h>
#include <type_traits>

namespace sglang::inkling2_sconv {

constexpr int kVec = 4;
constexpr int kThreads = 128;

using bf16 = __nv_bfloat16;

// kVec contiguous elements of T, kept in their storage type.
template <typename T>
struct Vec {
  using Raw = std::
      conditional_t<sizeof(T) * kVec % 16 == 0, uint4, std::conditional_t<sizeof(T) * kVec % 8 == 0, uint2, uint32_t>>;
  static constexpr int kRaw = sizeof(T) * kVec / sizeof(Raw);
  Raw raw[kRaw];
  __device__ __forceinline__ void load(T const* p) {
#pragma unroll
    for (int i = 0; i < kRaw; ++i)
      raw[i] = reinterpret_cast<Raw const*>(p)[i];
  }
  __device__ __forceinline__ void zero() {
#pragma unroll
    for (int i = 0; i < kRaw; ++i)
      raw[i] = Raw{};
  }
  __device__ __forceinline__ float operator[](int i) const {
    T v = reinterpret_cast<T const*>(raw)[i];
    if constexpr (sizeof(T) == 2)
      return __bfloat162float(v);
    else
      return v;
  }
  __device__ __forceinline__ void set(float const (&v)[kVec]) {
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      if constexpr (sizeof(T) == 2)
        reinterpret_cast<T*>(raw)[i] = __float2bfloat16_rn(v[i]);
      else
        reinterpret_cast<T*>(raw)[i] = v[i];
    }
  }
  __device__ __forceinline__ void store(T* p) const {
#pragma unroll
    for (int i = 0; i < kRaw; ++i)
      reinterpret_cast<Raw*>(p)[i] = raw[i];
  }
};

__device__ __forceinline__ float round_bf16(float v) {
  return __bfloat162float(__float2bfloat16_rn(v));
}

// v rounded to T, as Triton's .to(T).to(float32).
template <typename T>
__device__ __forceinline__ float round_to(float v) {
  if constexpr (std::is_same_v<T, bf16>)
    return round_bf16(v);
  else
    return v;
}

__device__ __forceinline__ float to_f(float v) {
  return v;
}
__device__ __forceinline__ float to_f(bf16 v) {
  return __bfloat162float(v);
}

struct Params {
  void const* x;
  int64_t x_rows;
  int64_t sx;
  void const* weight;
  int64_t sw0, sw1;
  bf16 const* dynamic;
  void* cache;
  int64_t sc0, sc1;
  int64_t const* indices;
  bool const* mask;
  int64_t const* cu;
  int32_t const* seq;
  bf16* y;
  bool const* track_mask;
  int64_t const* track_indices;
  int32_t const* src2dst;
  void const* partial;
  void const* attention;
  void* out;
  void* window;
  int64_t swb, swt, sww;
  int32_t const* window_rows;  // optional window row per sequence
  int d, head_dim;
  float scale;
  bool packed_weight;  // static [D, W] weights, row-major and 16-byte aligned
};

template <int TOP_K, typename TX>
struct Gather {
  Vec<TX> rows[TOP_K];
  __device__ __forceinline__ void load(Params const& p, int r, int col) {
#pragma unroll
    for (int k = 0; k < TOP_K; ++k) {
      int32_t const dst = p.src2dst[int64_t(r) * TOP_K + k];
      if (dst >= 0 && int64_t(dst) < p.x_rows)
        rows[k].load(static_cast<TX const*>(p.x) + int64_t(dst) * p.sx + col);
      else
        rows[k].zero();
    }
  }
  // bf16(sum of the rows in top-k order), as post_reorder rounds it (FP32 rows:
  // the Triton kernel's ROUND_BF16).
  __device__ __forceinline__ float operator[](int i) const {
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < TOP_K; ++k)
      acc = __fadd_rn(acc, rows[k][i]);
    return round_bf16(acc);
  }
};

// EPILOGUE 0 stores y; 1 stores partial + attention + y; 2 attention + y.

__device__ __forceinline__ uint4 ld_u4_cs(void const* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ void st_u4_cs(void* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ float bf16_lo_f32(uint32_t v) {
  return __uint_as_float(v << 16);
}

__device__ __forceinline__ float bf16_hi_f32(uint32_t v) {
  return __uint_as_float(v & 0xFFFF0000u);
}

__device__ __forceinline__ uint32_t pack_bf16x2_rn(float lo, float hi) {
  uint32_t out;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
  return out;
}

template <bool kFirst>
__device__ __forceinline__ void fma_tap_scalar(
    uint4 xv, uint4 wv,
    float& a0, float& a1, float& a2, float& a3,
    float& a4, float& a5, float& a6, float& a7) {
  a0 = __fmaf_rn(bf16_lo_f32(xv.x), bf16_lo_f32(wv.x), kFirst ? 0.0f : a0);
  a1 = __fmaf_rn(bf16_hi_f32(xv.x), bf16_hi_f32(wv.x), kFirst ? 0.0f : a1);
  a2 = __fmaf_rn(bf16_lo_f32(xv.y), bf16_lo_f32(wv.y), kFirst ? 0.0f : a2);
  a3 = __fmaf_rn(bf16_hi_f32(xv.y), bf16_hi_f32(wv.y), kFirst ? 0.0f : a3);
  a4 = __fmaf_rn(bf16_lo_f32(xv.z), bf16_lo_f32(wv.z), kFirst ? 0.0f : a4);
  a5 = __fmaf_rn(bf16_hi_f32(xv.z), bf16_hi_f32(wv.z), kFirst ? 0.0f : a5);
  a6 = __fmaf_rn(bf16_lo_f32(xv.w), bf16_lo_f32(wv.w), kFirst ? 0.0f : a6);
  a7 = __fmaf_rn(bf16_hi_f32(xv.w), bf16_hi_f32(wv.w), kFirst ? 0.0f : a7);
}

template <typename T>
__device__ __forceinline__ uint4 load_weight_tap_u4(T const* w, int col, int64_t sw0, int64_t sw1, int tap) {
  float f0 = to_f(w[int64_t(col + 0) * sw0 + tap * sw1]);
  float f1 = to_f(w[int64_t(col + 1) * sw0 + tap * sw1]);
  float f2 = to_f(w[int64_t(col + 2) * sw0 + tap * sw1]);
  float f3 = to_f(w[int64_t(col + 3) * sw0 + tap * sw1]);
  float f4 = to_f(w[int64_t(col + 4) * sw0 + tap * sw1]);
  float f5 = to_f(w[int64_t(col + 5) * sw0 + tap * sw1]);
  float f6 = to_f(w[int64_t(col + 6) * sw0 + tap * sw1]);
  float f7 = to_f(w[int64_t(col + 7) * sw0 + tap * sw1]);
  return make_uint4(
      pack_bf16x2_rn(f0, f1),
      pack_bf16x2_rn(f2, f3),
      pack_bf16x2_rn(f4, f5),
      pack_bf16x2_rn(f6, f7));
}

template <bool RESIDUAL, int EPILOGUE, typename TA, typename TO>
__device__ __forceinline__ void emit_row_w4_reg(
    uint4 r0, uint4 r1, uint4 r2, uint4 r3,
    uint4 wt0, uint4 wt1, uint4 wt2, uint4 wt3,
    float scale,
    void const* attn_base,
    void const* part_base,
    bf16* y_base,
    void* out_base,
    int64_t out_off,
    uint4 pref_a,
    uint4 pref_p,
    bool has_pref) {
  float a0, a1, a2, a3, a4, a5, a6, a7;
  fma_tap_scalar<true>(r0, wt0, a0, a1, a2, a3, a4, a5, a6, a7);
  fma_tap_scalar<false>(r1, wt1, a0, a1, a2, a3, a4, a5, a6, a7);
  fma_tap_scalar<false>(r2, wt2, a0, a1, a2, a3, a4, a5, a6, a7);
  fma_tap_scalar<false>(r3, wt3, a0, a1, a2, a3, a4, a5, a6, a7);
  if constexpr (RESIDUAL) {
    a0 = __fadd_rn(a0, bf16_lo_f32(r3.x));
    a1 = __fadd_rn(a1, bf16_hi_f32(r3.x));
    a2 = __fadd_rn(a2, bf16_lo_f32(r3.y));
    a3 = __fadd_rn(a3, bf16_hi_f32(r3.y));
    a4 = __fadd_rn(a4, bf16_lo_f32(r3.z));
    a5 = __fadd_rn(a5, bf16_hi_f32(r3.z));
    a6 = __fadd_rn(a6, bf16_lo_f32(r3.w));
    a7 = __fadd_rn(a7, bf16_hi_f32(r3.w));
  }
  a0 = __fmul_rn(a0, scale); a1 = __fmul_rn(a1, scale);
  a2 = __fmul_rn(a2, scale); a3 = __fmul_rn(a3, scale);
  a4 = __fmul_rn(a4, scale); a5 = __fmul_rn(a5, scale);
  a6 = __fmul_rn(a6, scale); a7 = __fmul_rn(a7, scale);

  if constexpr (EPILOGUE == 0) {
    uint4 out_u4 = make_uint4(
        pack_bf16x2_rn(a0, a1),
        pack_bf16x2_rn(a2, a3),
        pack_bf16x2_rn(a4, a5),
        pack_bf16x2_rn(a6, a7));
    st_u4_cs(y_base + out_off, out_u4);
  } else if constexpr (std::is_same_v<TA, bf16> && std::is_same_v<TO, bf16>) {
    uint4 const y_u4 = make_uint4(
        pack_bf16x2_rn(a0, a1),
        pack_bf16x2_rn(a2, a3),
        pack_bf16x2_rn(a4, a5),
        pack_bf16x2_rn(a6, a7));
    uint4 const av = has_pref ? pref_a : ld_u4_cs(static_cast<bf16 const*>(attn_base) + out_off);
    if constexpr (EPILOGUE == 1) {
      uint4 const pv = has_pref ? pref_p : ld_u4_cs(static_cast<bf16 const*>(part_base) + out_off);
      float t0 = __fadd_rn(__fadd_rn(__fadd_rn(0.0f, bf16_lo_f32(pv.x)), bf16_lo_f32(av.x)), bf16_lo_f32(y_u4.x));
      float t1 = __fadd_rn(__fadd_rn(__fadd_rn(0.0f, bf16_hi_f32(pv.x)), bf16_hi_f32(av.x)), bf16_hi_f32(y_u4.x));
      float t2 = __fadd_rn(__fadd_rn(__fadd_rn(0.0f, bf16_lo_f32(pv.y)), bf16_lo_f32(av.y)), bf16_lo_f32(y_u4.y));
      float t3 = __fadd_rn(__fadd_rn(__fadd_rn(0.0f, bf16_hi_f32(pv.y)), bf16_hi_f32(av.y)), bf16_hi_f32(y_u4.y));
      float t4 = __fadd_rn(__fadd_rn(__fadd_rn(0.0f, bf16_lo_f32(pv.z)), bf16_lo_f32(av.z)), bf16_lo_f32(y_u4.z));
      float t5 = __fadd_rn(__fadd_rn(__fadd_rn(0.0f, bf16_hi_f32(pv.z)), bf16_hi_f32(av.z)), bf16_hi_f32(y_u4.z));
      float t6 = __fadd_rn(__fadd_rn(__fadd_rn(0.0f, bf16_lo_f32(pv.w)), bf16_lo_f32(av.w)), bf16_lo_f32(y_u4.w));
      float t7 = __fadd_rn(__fadd_rn(__fadd_rn(0.0f, bf16_hi_f32(pv.w)), bf16_hi_f32(av.w)), bf16_hi_f32(y_u4.w));
      st_u4_cs(static_cast<bf16*>(out_base) + out_off, make_uint4(
          pack_bf16x2_rn(t0, t1), pack_bf16x2_rn(t2, t3), pack_bf16x2_rn(t4, t5), pack_bf16x2_rn(t6, t7)));
    } else {
      float t0 = __fadd_rn(bf16_lo_f32(av.x), bf16_lo_f32(y_u4.x));
      float t1 = __fadd_rn(bf16_hi_f32(av.x), bf16_hi_f32(y_u4.x));
      float t2 = __fadd_rn(bf16_lo_f32(av.y), bf16_lo_f32(y_u4.y));
      float t3 = __fadd_rn(bf16_hi_f32(av.y), bf16_hi_f32(y_u4.y));
      float t4 = __fadd_rn(bf16_lo_f32(av.z), bf16_lo_f32(y_u4.z));
      float t5 = __fadd_rn(bf16_hi_f32(av.z), bf16_hi_f32(y_u4.z));
      float t6 = __fadd_rn(bf16_lo_f32(av.w), bf16_lo_f32(y_u4.w));
      float t7 = __fadd_rn(bf16_hi_f32(av.w), bf16_hi_f32(y_u4.w));
      st_u4_cs(static_cast<bf16*>(out_base) + out_off, make_uint4(
          pack_bf16x2_rn(t0, t1), pack_bf16x2_rn(t2, t3), pack_bf16x2_rn(t4, t5), pack_bf16x2_rn(t6, t7)));
    }
  } else {
    float4 const af0 = *reinterpret_cast<float4 const*>(static_cast<float const*>(attn_base) + out_off);
    float4 const af1 = *reinterpret_cast<float4 const*>(static_cast<float const*>(attn_base) + out_off + 4);
    float y0 = round_bf16(a0), y1 = round_bf16(a1), y2 = round_bf16(a2), y3 = round_bf16(a3);
    float y4 = round_bf16(a4), y5 = round_bf16(a5), y6 = round_bf16(a6), y7 = round_bf16(a7);
    float4 o0, o1;
    if constexpr (EPILOGUE == 1) {
      float4 const pf0 = *reinterpret_cast<float4 const*>(static_cast<float const*>(part_base) + out_off);
      float4 const pf1 = *reinterpret_cast<float4 const*>(static_cast<float const*>(part_base) + out_off + 4);
      o0 = make_float4(
          __fadd_rn(__fadd_rn(__fadd_rn(0.0f, pf0.x), af0.x), y0),
          __fadd_rn(__fadd_rn(__fadd_rn(0.0f, pf0.y), af0.y), y1),
          __fadd_rn(__fadd_rn(__fadd_rn(0.0f, pf0.z), af0.z), y2),
          __fadd_rn(__fadd_rn(__fadd_rn(0.0f, pf0.w), af0.w), y3));
      o1 = make_float4(
          __fadd_rn(__fadd_rn(__fadd_rn(0.0f, pf1.x), af1.x), y4),
          __fadd_rn(__fadd_rn(__fadd_rn(0.0f, pf1.y), af1.y), y5),
          __fadd_rn(__fadd_rn(__fadd_rn(0.0f, pf1.z), af1.z), y6),
          __fadd_rn(__fadd_rn(__fadd_rn(0.0f, pf1.w), af1.w), y7));
    } else {
      o0 = make_float4(__fadd_rn(af0.x, y0), __fadd_rn(af0.y, y1), __fadd_rn(af0.z, y2), __fadd_rn(af0.w, y3));
      o1 = make_float4(__fadd_rn(af1.x, y4), __fadd_rn(af1.y, y5), __fadd_rn(af1.z, y6), __fadd_rn(af1.w, y7));
    }
    *reinterpret_cast<float4*>(static_cast<float*>(out_base) + out_off) = o0;
    *reinterpret_cast<float4*>(static_cast<float*>(out_base) + out_off + 4) = o1;
  }
}

template <typename TC>
__device__ __forceinline__ uint4 load_cache_u4(TC const* slot_cache, int64_t off) {
  if constexpr (std::is_same_v<TC, bf16>) {
    return ld_u4_cs(slot_cache + off);
  } else {
    float4 const f0 = *reinterpret_cast<float4 const*>(slot_cache + off);
    float4 const f1 = *reinterpret_cast<float4 const*>(slot_cache + off + 4);
    return make_uint4(
        pack_bf16x2_rn(f0.x, f0.y),
        pack_bf16x2_rn(f0.z, f0.w),
        pack_bf16x2_rn(f1.x, f1.y),
        pack_bf16x2_rn(f1.z, f1.w));
  }
}

// Zero-spill, zero-SMEM, zero-syncthreads register-shift prefill kernel (v3):
// - Eliminates ALL local arrays & address-of (&) ops so nvcc keeps 100% of state in registers (0 local spills).
// - Uses 1-cycle bit-shift bf16->f32 and single-instruction cvt.rn.bf16x2.f32.
// - 4 warps M (16 rows/warp -> 64 rows/CTA) x 32 lanes N (256 cols/CTA -> 18 exact blocks for D=4608).
// - Hoists warp_interior check ONCE per warp, unrolls 4-row (EPILOGUE=0) / 2-row (EPILOGUE=1/2) MLP prefetch.
template <int W, bool RESIDUAL, int EPILOGUE, typename TW, typename TC, typename TA, typename TO>
__global__ __launch_bounds__(128) void sconv_prefill_regshift_kernel(Params p, int rows) {
  static_assert(W == 4, "sconv_prefill_regshift_kernel specializes W=4");
  constexpr int kWarpsM = 4;
  constexpr int kWarpRows = 16;
  constexpr int kBM = kWarpsM * kWarpRows;
  int const warp = int(threadIdx.x) >> 5;
  int const lane = int(threadIdx.x) & 31;
  int const w_r0 = int(blockIdx.x) * kBM + warp * kWarpRows;
  int const col = (int(blockIdx.y) * 32 + lane) * 8;
  if (w_r0 >= rows || col >= p.d) return;
  int const w_r_end = (w_r0 + kWarpRows < rows) ? (w_r0 + kWarpRows) : rows;

  TW const* w = static_cast<TW const*>(p.weight);
  uint4 const wt0 = load_weight_tap_u4(w, col, p.sw0, p.sw1, 0);
  uint4 const wt1 = load_weight_tap_u4(w, col, p.sw0, p.sw1, 1);
  uint4 const wt2 = load_weight_tap_u4(w, col, p.sw0, p.sw1, 2);
  uint4 const wt3 = load_weight_tap_u4(w, col, p.sw0, p.sw1, 3);

  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");

  bf16 const* x_ptr = static_cast<bf16 const*>(p.x);
  uint4 const zero4 = make_uint4(0u, 0u, 0u, 0u);

  int32_t const seq0 = p.seq[w_r0];
  int32_t const seq1 = p.seq[w_r_end - 1];
  if (seq0 == seq1 && w_r0 - 3 >= int(p.cu[seq0])) {
    uint4 h0 = ld_u4_cs(x_ptr + int64_t(w_r0 - 3) * p.sx + col);
    uint4 h1 = ld_u4_cs(x_ptr + int64_t(w_r0 - 2) * p.sx + col);
    uint4 h2 = ld_u4_cs(x_ptr + int64_t(w_r0 - 1) * p.sx + col);

    int row = w_r0;
    if constexpr (EPILOGUE == 0) {
      for (; row + 3 < w_r_end; row += 4) {
        uint4 const x0 = ld_u4_cs(x_ptr + int64_t(row + 0) * p.sx + col);
        uint4 const x1 = ld_u4_cs(x_ptr + int64_t(row + 1) * p.sx + col);
        uint4 const x2 = ld_u4_cs(x_ptr + int64_t(row + 2) * p.sx + col);
        uint4 const x3 = ld_u4_cs(x_ptr + int64_t(row + 3) * p.sx + col);
        emit_row_w4_reg<RESIDUAL, 0, TA, TO>(h0, h1, h2, x0, wt0, wt1, wt2, wt3, p.scale, nullptr, nullptr, p.y, nullptr, int64_t(row + 0) * p.d + col, zero4, zero4, false);
        emit_row_w4_reg<RESIDUAL, 0, TA, TO>(h1, h2, x0, x1, wt0, wt1, wt2, wt3, p.scale, nullptr, nullptr, p.y, nullptr, int64_t(row + 1) * p.d + col, zero4, zero4, false);
        emit_row_w4_reg<RESIDUAL, 0, TA, TO>(h2, x0, x1, x2, wt0, wt1, wt2, wt3, p.scale, nullptr, nullptr, p.y, nullptr, int64_t(row + 2) * p.d + col, zero4, zero4, false);
        emit_row_w4_reg<RESIDUAL, 0, TA, TO>(x0, x1, x2, x3, wt0, wt1, wt2, wt3, p.scale, nullptr, nullptr, p.y, nullptr, int64_t(row + 3) * p.d + col, zero4, zero4, false);
        h0 = x1; h1 = x2; h2 = x3;
      }
    } else {
      for (; row + 1 < w_r_end; row += 2) {
        int64_t const off0 = int64_t(row + 0) * p.d + col;
        int64_t const off1 = int64_t(row + 1) * p.d + col;
        uint4 const x0 = ld_u4_cs(x_ptr + int64_t(row + 0) * p.sx + col);
        uint4 const x1 = ld_u4_cs(x_ptr + int64_t(row + 1) * p.sx + col);
        uint4 a0 = zero4, a1 = zero4, pt0 = zero4, pt1 = zero4;
        if constexpr (std::is_same_v<TA, bf16> && std::is_same_v<TO, bf16>) {
          a0 = ld_u4_cs(static_cast<bf16 const*>(p.attention) + off0);
          a1 = ld_u4_cs(static_cast<bf16 const*>(p.attention) + off1);
          if constexpr (EPILOGUE == 1) {
            pt0 = ld_u4_cs(static_cast<bf16 const*>(p.partial) + off0);
            pt1 = ld_u4_cs(static_cast<bf16 const*>(p.partial) + off1);
          }
        }
        emit_row_w4_reg<RESIDUAL, EPILOGUE, TA, TO>(h0, h1, h2, x0, wt0, wt1, wt2, wt3, p.scale, p.attention, p.partial, p.y, p.out, off0, a0, pt0, true);
        emit_row_w4_reg<RESIDUAL, EPILOGUE, TA, TO>(h1, h2, x0, x1, wt0, wt1, wt2, wt3, p.scale, p.attention, p.partial, p.y, p.out, off1, a1, pt1, true);
        h0 = h2; h1 = x0; h2 = x1;
      }
    }
    for (; row < w_r_end; ++row) {
      uint4 const x0 = ld_u4_cs(x_ptr + int64_t(row) * p.sx + col);
      emit_row_w4_reg<RESIDUAL, EPILOGUE, TA, TO>(h0, h1, h2, x0, wt0, wt1, wt2, wt3, p.scale, p.attention, p.partial, p.y, p.out, int64_t(row) * p.d + col, zero4, zero4, false);
      h0 = h1; h1 = h2; h2 = x0;
    }
    return;
  }

  // Boundary-aware path (rare: first 3 rows of a sequence).
  TC const* cache = static_cast<TC const*>(p.cache);
  int const r_m3 = (w_r0 - 3 < 0) ? 0 : ((w_r0 - 3 >= rows) ? (rows - 1) : (w_r0 - 3));
  int const r_m2 = (w_r0 - 2 < 0) ? 0 : ((w_r0 - 2 >= rows) ? (rows - 1) : (w_r0 - 2));
  int const r_m1 = (w_r0 - 1 < 0) ? 0 : ((w_r0 - 1 >= rows) ? (rows - 1) : (w_r0 - 1));
  uint4 h0 = ld_u4_cs(x_ptr + int64_t(r_m3) * p.sx + col);
  uint4 h1 = ld_u4_cs(x_ptr + int64_t(r_m2) * p.sx + col);
  uint4 h2 = ld_u4_cs(x_ptr + int64_t(r_m1) * p.sx + col);
  for (int row = w_r0; row < w_r_end; ++row) {
    uint4 const x0 = ld_u4_cs(x_ptr + int64_t(row) * p.sx + col);
    int32_t const seq = p.seq[row];
    int64_t const bos = p.cu[seq];
    int64_t const slot = p.indices[seq];
    bool const has_cache = p.mask[seq] && slot > 0;
    TC const* sc = has_cache ? (cache + slot * p.sc0 + col) : nullptr;
    uint4 t0 = (row - 3 >= bos) ? h0 : (has_cache ? load_cache_u4(sc, int64_t(row - bos) * p.sc1) : zero4);
    uint4 t1 = (row - 2 >= bos) ? h1 : (has_cache ? load_cache_u4(sc, int64_t(row - bos + 1) * p.sc1) : zero4);
    uint4 t2 = (row - 1 >= bos) ? h2 : (has_cache ? load_cache_u4(sc, int64_t(row - bos + 2) * p.sc1) : zero4);
    emit_row_w4_reg<RESIDUAL, EPILOGUE, TA, TO>(t0, t1, t2, x0, wt0, wt1, wt2, wt3, p.scale, p.attention, p.partial, p.y, p.out, int64_t(row) * p.d + col, zero4, zero4, false);
    h0 = h1; h1 = h2; h2 = x0;
  }
}

template <
    int W,
    int TOP_K,
    bool DYNAMIC,
    bool DECODE,
    bool WINDOW,
    bool RESIDUAL,
    int EPILOGUE,
    typename TX,
    typename TW,
    typename TC,
    typename TA,
    typename TO>
__global__ void __launch_bounds__(kThreads) sconv_kernel(Params p) {
  // Decode and MTP verify read their metadata, static weights, and conv cache
  // before waiting on the previous kernel, which writes none of them.
  constexpr bool kEarly = DECODE || WINDOW;
  if constexpr (!kEarly) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;");
  }
  int const row = blockIdx.x;
  int const col = (blockIdx.y * kThreads + threadIdx.x) * kVec;
  if (col >= p.d) return;
  int const seq = DECODE ? row : p.seq[row];
  int const bos = DECODE ? row : int(p.cu[seq]);
  int64_t const slot = p.indices[seq];
  bool const in_pool = p.mask[seq];
  bool const has_cache = in_pool && slot > 0;
  TC* cache = static_cast<TC*>(p.cache);
  TC* slot_cache = cache + slot * p.sc0 + col;

  Vec<TC> lag_cache[W];
#pragma unroll
  for (int lag = 1; lag < W; ++lag) {
    int const src = row - lag;
    if (src < bos && (WINDOW ? in_pool : has_cache))
      lag_cache[lag].load(slot_cache + int64_t(src - bos + W - 1) * p.sc1);
    else
      lag_cache[lag].zero();
  }

  float weight[W][kVec];
  TW const* w = static_cast<TW const*>(p.weight);
  if constexpr (!DYNAMIC) {
    if (p.packed_weight) {
#pragma unroll
      for (int chunk = 0; chunk < W; ++chunk) {
        Vec<TW> v;
        v.load(w + int64_t(col) * W + chunk * kVec);
#pragma unroll
        for (int j = 0; j < kVec; ++j)
          weight[(chunk * kVec + j) % W][(chunk * kVec + j) / W] = round_to<TX>(v[j]);
      }
    } else {
#pragma unroll
      for (int i = 0; i < kVec; ++i)
#pragma unroll
        for (int tap = 0; tap < W; ++tap)
          weight[tap][i] = round_to<TX>(to_f(w[int64_t(col + i) * p.sw0 + tap * p.sw1]));
    }
  }

  if constexpr (kEarly) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;");
  }
  constexpr bool kGather = TOP_K > 0;
  constexpr int kRowLoads = DECODE ? 1 : W;
  using Row = std::conditional_t<kGather, Gather<kGather ? TOP_K : 1, TX>, Vec<TX>>;
  Row xs[kRowLoads];
#pragma unroll
  for (int lag = 0; lag < kRowLoads; ++lag) {
    int const src = max(row - lag, 0);
    if constexpr (kGather)
      xs[lag].load(p, src, col);
    else
      xs[lag].load(static_cast<TX const*>(p.x) + int64_t(src) * p.sx + col);
  }
  if constexpr (DYNAMIC) {
#pragma unroll
    for (int lag = 0; lag < W; ++lag) {
      Vec<TW> v;
      v.load(w + lag * p.sw0 + col);
      float dyn = __bfloat162float(p.dynamic[(int64_t(row) * (p.d / p.head_dim) + col / p.head_dim) * W + lag]);
#pragma unroll
      for (int i = 0; i < kVec; ++i)
        weight[lag][i] = __fadd_rn(v[i], dyn);
    }
  }

  float current[kVec];
#pragma unroll
  for (int i = 0; i < kVec; ++i)
    current[i] = xs[0][i];

  float acc[kVec];
#pragma unroll
  for (int tap = 0; tap < W; ++tap) {
    int const lag = DYNAMIC ? tap : W - 1 - tap;
    bool const from_x = row - lag >= bos;
    float value[kVec];
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      if (lag == 0 || (kGather && DECODE && from_x))
        value[i] = current[i];
      else if (!from_x)
        value[i] = has_cache ? lag_cache[lag][i] : 0.0f;
      else
        value[i] = xs[kRowLoads > 1 ? lag : 0][i];
    }
    if constexpr (WINDOW) {
      if (lag < W - 1 && in_pool) {
        Vec<TC> raw;
        if (!from_x && !has_cache) {
          raw = lag_cache[lag];
        } else {
          raw.set(value);
        }
        int64_t const window_row = p.window_rows != nullptr ? p.window_rows[seq] : seq;
        raw.store(static_cast<TC*>(p.window) + window_row * p.swb + (row - bos) * p.swt + (W - 2 - lag) * p.sww + col);
      }
    }
    float const* wt = weight[DYNAMIC ? lag : tap];
#pragma unroll
    for (int i = 0; i < kVec; ++i)
      acc[i] =
          (DYNAMIC && tap == 0) ? __fmul_rn(value[i], wt[i]) : __fmaf_rn(value[i], wt[i], tap == 0 ? 0.0f : acc[i]);
  }
#pragma unroll
  for (int i = 0; i < kVec; ++i) {
    if constexpr (RESIDUAL) acc[i] = __fadd_rn(acc[i], current[i]);
    acc[i] = __fmul_rn(acc[i], p.scale);
  }
  if constexpr (EPILOGUE == 0) {
    Vec<bf16> y;
    y.set(acc);
    y.store(p.y + int64_t(row) * p.d + col);
  } else {
    Vec<TA> attention;
    attention.load(static_cast<TA const*>(p.attention) + int64_t(row) * p.d + col);
    float total[kVec];
    if constexpr (EPILOGUE == 1) {
      Vec<TO> partial;
      partial.load(static_cast<TO const*>(p.partial) + int64_t(row) * p.d + col);
#pragma unroll
      for (int i = 0; i < kVec; ++i)
        total[i] = __fadd_rn(__fadd_rn(__fadd_rn(0.0f, partial[i]), attention[i]), round_to<TX>(acc[i]));
    } else {
#pragma unroll
      for (int i = 0; i < kVec; ++i)
        total[i] = __fadd_rn(attention[i], round_to<TX>(acc[i]));
    }
    Vec<TO> out;
    out.set(total);
    out.store(static_cast<TO*>(p.out) + int64_t(row) * p.d + col);
  }
  if constexpr (DECODE) {
    if (has_cache) {
      bool const track = p.track_mask != nullptr && p.track_mask[seq];
      TC* dest = track ? cache + p.track_indices[seq] * p.sc0 + col : nullptr;
#pragma unroll
      for (int tap = 0; tap < W - 1; ++tap) {
        Vec<TC> value;
        if (tap == W - 2)
          value.set(current);
        else
          value = lag_cache[W - 2 - tap];
        value.store(slot_cache + tap * p.sc1);
        if (track) value.store(dest + tap * p.sc1);
      }
    }
  }
}

template <
    int W,
    int TOP_K,
    bool DYNAMIC,
    bool DECODE,
    bool WINDOW,
    bool RESIDUAL,
    int EPILOGUE,
    typename TX,
    typename TW,
    typename TC,
    typename TA,
    typename TO>
void run(
    tvm::ffi::TensorView x,
    int64_t rows,
    int64_t sx,
    int64_t weight,
    int64_t sw0,
    int64_t sw1,
    int64_t dynamic,
    int64_t cache,
    int64_t sc0,
    int64_t sc1,
    int64_t indices,
    int64_t mask,
    int64_t cu,
    int64_t seq,
    int64_t y,
    int64_t track_mask,
    int64_t track_indices,
    int64_t src2dst,
    int64_t partial,
    int64_t attention,
    int64_t out,
    int64_t window,
    int64_t swb,
    int64_t swt,
    int64_t sww,
    int64_t window_rows,
    int64_t d,
    int64_t head_dim,
    double scale) {
  host::RuntimeCheck(d % kVec == 0 && sx % kVec == 0, "sconv rows must be 8-element aligned");
  Params p{
      x.data_ptr(),
      x.size(0),
      sx,
      reinterpret_cast<void const*>(weight),
      sw0,
      sw1,
      reinterpret_cast<bf16 const*>(dynamic),
      reinterpret_cast<void*>(cache),
      sc0,
      sc1,
      reinterpret_cast<int64_t const*>(indices),
      reinterpret_cast<bool const*>(mask),
      reinterpret_cast<int64_t const*>(cu),
      reinterpret_cast<int32_t const*>(seq),
      reinterpret_cast<bf16*>(y),
      reinterpret_cast<bool const*>(track_mask),
      reinterpret_cast<int64_t const*>(track_indices),
      reinterpret_cast<int32_t const*>(src2dst),
      reinterpret_cast<void const*>(partial),
      reinterpret_cast<void const*>(attention),
      reinterpret_cast<void*>(out),
      reinterpret_cast<void*>(window),
      swb,
      swt,
      sww,
      reinterpret_cast<int32_t const*>(window_rows),
      int(d),
      int(head_dim),
      float(scale),
      !DYNAMIC && sw0 == W && sw1 == 1 && weight % 16 == 0};
  if constexpr (
      !DYNAMIC && !DECODE && TOP_K == 0 && !WINDOW && W == 4 &&
      std::is_same_v<TX, bf16> && (EPILOGUE == 0 || std::is_same_v<TA, TO>)) {
    if (rows >= 256 && (d % 8 == 0) && (sx % 8 == 0)) {
      dim3 grid(int((rows + 63) / 64), int((d + 255) / 256));
      host::LaunchKernel(grid, 128, x.device())
          .enable_pdl(true)(
              sconv_prefill_regshift_kernel<W, RESIDUAL, EPILOGUE, TW, TC, TA, TO>,
              p,
              int(rows));
      return;
    }
  }
  int const groups = int(d / kVec);
  host::LaunchKernel(dim3(rows, (groups + kThreads - 1) / kThreads), kThreads, x.device())
      .enable_pdl(true)(sconv_kernel<W, TOP_K, DYNAMIC, DECODE, WINDOW, RESIDUAL, EPILOGUE, TX, TW, TC, TA, TO>, p);
}

}  // namespace sglang::inkling2_sconv
