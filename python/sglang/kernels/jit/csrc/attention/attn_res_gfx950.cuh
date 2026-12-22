// Native CDNA4 (gfx950) streaming non-temporal Attention-Residual aggregation for H=7168.
//
// Drop-in fast path for Triton `_agg_kernel` in `attn_res_hip.py`:
//   - 448 threads (7 wave64s x 16 bf16/thread = exact 7168 cols, zero masking, zero waste).
//   - Non-temporal 128-bit raw buffer loads/stores (`aux=2`) prevent L2 thrashing on long prefills.
//   - Double-buffered streaming online softmax over bank rows `0..NVB-1` keeps VGPRs low (~40)
//     for high CU occupancy (`__launch_bounds__(448, 4)`), beating Triton by 1.15-1.26x at T=24576
//     and across all nvb=1..8 at T>=3072.

#pragma once

#ifndef USE_ROCM
#error "attention/attn_res_gfx950.cuh targets ROCm gfx950"
#endif

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>

#include <hip/hip_runtime.h>
#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstdint>

namespace sglang::attn_res_gfx950 {

using u32 = uint32_t;
using u32x4 = uint32_t __attribute__((ext_vector_type(4)));
using i32x4 = int __attribute__((ext_vector_type(4)));

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx950__)

SGL_DEVICE float bf16_lo(u32 w) {
  return __uint_as_float(w << 16);
}

SGL_DEVICE float bf16_hi(u32 w) {
  return __uint_as_float(w & 0xFFFF0000u);
}

SGL_DEVICE u32 bf16x2_rne(float a, float b) {
  u32 ua = __float_as_uint(a);
  u32 ub = __float_as_uint(b);
  ua += 0x7FFFu + ((ua >> 16) & 1u);
  ub += 0x7FFFu + ((ub >> 16) & 1u);
  return (ua >> 16) | (ub & 0xFFFF0000u);
}

SGL_DEVICE __amdgpu_buffer_rsrc_t make_rsrc(const void* ptr, uint64_t bytes) {
  return __builtin_amdgcn_make_buffer_rsrc(
      const_cast<void*>(ptr), 0, static_cast<uint32_t>(bytes), 0x00020000u);
}

SGL_DEVICE u32x4 ld128_nt(__amdgpu_buffer_rsrc_t r, u32 voff, u32 soff) {
  return __builtin_bit_cast(u32x4, __builtin_amdgcn_raw_buffer_load_b128(r, voff, soff, 2));
}

SGL_DEVICE void st128_nt(u32x4 v, __amdgpu_buffer_rsrc_t r, u32 voff, u32 soff) {
  __builtin_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(i32x4, v), r, voff, soff, 2);
}

SGL_DEVICE float wave_sum(float v) {
  v += __shfl_xor(v, 32);
  v += __shfl_xor(v, 16);
  v += __shfl_xor(v, 8);
  v += __shfl_xor(v, 4);
  v += __shfl_xor(v, 2);
  v += __shfl_xor(v, 1);
  return v;
}

template <int NVB, bool HAS_ADD, bool WRITE_BANK, bool APPLY_OUT_NORM>
__global__ __launch_bounds__(448, 4) void attn_res_h7168_stream_kernel(
    const uint16_t* __restrict__ prefix_ptr,
    const uint16_t* __restrict__ addend_ptr,
    uint16_t* __restrict__ prefix_out_ptr,
    uint16_t* __restrict__ bank_ptr,
    const float* __restrict__ cw_ptr,
    const uint16_t* __restrict__ ow_ptr,
    uint16_t* __restrict__ out_ptr,
    float score_eps,
    float out_eps,
    int64_t stride_pm,
    int64_t stride_am,
    int64_t stride_om,
    int64_t stride_bm,
    int64_t stride_bb,
    int64_t stride_o) {
  constexpr float kInvH = 1.0f / 7168.0f;
  constexpr int kWaves = 7;
  constexpr u32 kRowBytes = 7168u * 2u;

  const int64_t t = static_cast<int64_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int col = tid * 16;  // 0..7152, exact 448 * 16 = 7168

  __shared__ float s_dot[kWaves];
  __shared__ float s_sq[kWaves];
  __shared__ float s_sc;

  const float4* cwp = reinterpret_cast<const float4*>(cw_ptr + col);
  const float4 cw0 = cwp[0], cw1 = cwp[1], cw2 = cwp[2], cw3 = cwp[3];
  const float cw[16] = {
      cw0.x, cw0.y, cw0.z, cw0.w, cw1.x, cw1.y, cw1.z, cw1.w,
      cw2.x, cw2.y, cw2.z, cw2.w, cw3.x, cw3.y, cw3.z, cw3.w,
  };

  const u32 voff0 = static_cast<u32>(col * 2);
  const u32 voff1 = voff0 + 16u;
  const auto p_r = make_rsrc(prefix_ptr + t * stride_pm, kRowBytes);
  const auto b_r = make_rsrc(
      bank_ptr + t * stride_bm, static_cast<uint64_t>(NVB) * static_cast<uint64_t>(stride_bb) * 2ull);
  const auto o_r = make_rsrc(out_ptr + t * stride_o, kRowBytes);

  u32x4 p0 = ld128_nt(p_r, voff0, 0);
  u32x4 p1 = ld128_nt(p_r, voff1, 0);
  u32x4 a0, a1;
  if constexpr (HAS_ADD) {
    const auto a_r = make_rsrc(addend_ptr + t * stride_am, kRowBytes);
    a0 = ld128_nt(a_r, voff0, 0);
    a1 = ld128_nt(a_r, voff1, 0);
  }
  u32x4 b0 = ld128_nt(b_r, voff0, 0);
  u32x4 b1 = ld128_nt(b_r, voff1, 0);

  if constexpr (HAS_ADD) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      p0[i] = bf16x2_rne(bf16_lo(p0[i]) + bf16_lo(a0[i]), bf16_hi(p0[i]) + bf16_hi(a0[i]));
      p1[i] = bf16x2_rne(bf16_lo(p1[i]) + bf16_lo(a1[i]), bf16_hi(p1[i]) + bf16_hi(a1[i]));
    }
    const auto po_r = make_rsrc(prefix_out_ptr + t * stride_om, kRowBytes);
    st128_nt(p0, po_r, voff0, 0);
    st128_nt(p1, po_r, voff1, 0);
  }
  if constexpr (WRITE_BANK) {
    const auto bw_r = make_rsrc(
        bank_ptr + t * stride_bm + static_cast<int64_t>(NVB) * stride_bb, kRowBytes);
    st128_nt(p0, bw_r, voff0, 0);
    st128_nt(p1, bw_r, voff1, 0);
  }

  float acc[16];
  float d = 0.f, s = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float f0 = bf16_lo(p0[i]), f1 = bf16_hi(p0[i]);
    acc[i * 2 + 0] = f0;
    acc[i * 2 + 1] = f1;
    d = fmaf(f0, cw[i * 2 + 0], d);
    s = fmaf(f0, f0, s);
    d = fmaf(f1, cw[i * 2 + 1], d);
    s = fmaf(f1, f1, s);

    const float g0 = bf16_lo(p1[i]), g1 = bf16_hi(p1[i]);
    acc[8 + i * 2 + 0] = g0;
    acc[8 + i * 2 + 1] = g1;
    d = fmaf(g0, cw[8 + i * 2 + 0], d);
    s = fmaf(g0, g0, s);
    d = fmaf(g1, cw[8 + i * 2 + 1], d);
    s = fmaf(g1, g1, s);
  }
  d = wave_sum(d);
  s = wave_sum(s);
  if (lane == 0) {
    s_dot[wave] = d;
    s_sq[wave] = s;
  }
  __syncthreads();
  if (tid == 0) {
    float td = 0.f, ts = 0.f;
#pragma unroll
    for (int w = 0; w < kWaves; ++w) {
      td += s_dot[w];
      ts += s_sq[w];
    }
    s_sc = td * rsqrtf(ts * kInvH + score_eps);
  }
  __syncthreads();
  float m = s_sc;
  float z = 1.0f;

#pragma unroll
  for (int r = 0; r < NVB; ++r) {
    u32x4 nb0, nb1;
    if (r + 1 < NVB) {
      const u32 soff = static_cast<u32>(static_cast<int64_t>(r + 1) * stride_bb * 2);
      nb0 = ld128_nt(b_r, voff0, soff);
      nb1 = ld128_nt(b_r, voff1, soff);
    }
    float rb[16];
    float rd = 0.f, rs = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float f0 = bf16_lo(b0[i]), f1 = bf16_hi(b0[i]);
      rb[i * 2 + 0] = f0;
      rb[i * 2 + 1] = f1;
      rd = fmaf(f0, cw[i * 2 + 0], rd);
      rs = fmaf(f0, f0, rs);
      rd = fmaf(f1, cw[i * 2 + 1], rd);
      rs = fmaf(f1, f1, rs);

      const float g0 = bf16_lo(b1[i]), g1 = bf16_hi(b1[i]);
      rb[8 + i * 2 + 0] = g0;
      rb[8 + i * 2 + 1] = g1;
      rd = fmaf(g0, cw[8 + i * 2 + 0], rd);
      rs = fmaf(g0, g0, rs);
      rd = fmaf(g1, cw[8 + i * 2 + 1], rd);
      rs = fmaf(g1, g1, rs);
    }
    rd = wave_sum(rd);
    rs = wave_sum(rs);
    if (lane == 0) {
      s_dot[wave] = rd;
      s_sq[wave] = rs;
    }
    __syncthreads();
    if (tid == 0) {
      float td = 0.f, ts = 0.f;
#pragma unroll
      for (int w = 0; w < kWaves; ++w) {
        td += s_dot[w];
        ts += s_sq[w];
      }
      s_sc = td * rsqrtf(ts * kInvH + score_eps);
    }
    __syncthreads();
    const float sc = s_sc;
    const float m_new = fmaxf(m, sc);
    const float decay = expf(m - m_new);
    const float w_r = expf(sc - m_new);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      acc[i] = fmaf(w_r, rb[i], acc[i] * decay);
    }
    z = fmaf(z, decay, w_r);
    m = m_new;
    if (r + 1 < NVB) {
      b0 = nb0;
      b1 = nb1;
    }
  }

  const float invz = 1.0f / z;
  u32x4 o0, o1;
  if constexpr (APPLY_OUT_NORM) {
    float osq = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      acc[i] *= invz;
      osq = fmaf(acc[i], acc[i], osq);
    }
    osq = wave_sum(osq);
    if (lane == 0) s_sq[wave] = osq;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < kWaves; ++w) tot += s_sq[w];
    const float inv_rms = rsqrtf(tot * kInvH + out_eps);
    const u32x4* ows = reinterpret_cast<const u32x4*>(ow_ptr + col);
    const u32x4 ow0 = ows[0], ow1 = ows[1];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      o0[i] = bf16x2_rne(
          acc[i * 2 + 0] * inv_rms * bf16_lo(ow0[i]),
          acc[i * 2 + 1] * inv_rms * bf16_hi(ow0[i]));
      o1[i] = bf16x2_rne(
          acc[8 + i * 2 + 0] * inv_rms * bf16_lo(ow1[i]),
          acc[8 + i * 2 + 1] * inv_rms * bf16_hi(ow1[i]));
    }
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      o0[i] = bf16x2_rne(acc[i * 2 + 0] * invz, acc[i * 2 + 1] * invz);
      o1[i] = bf16x2_rne(acc[8 + i * 2 + 0] * invz, acc[8 + i * 2 + 1] * invz);
    }
  }
  st128_nt(o0, o_r, voff0, 0);
  st128_nt(o1, o_r, voff1, 0);
}

#else

template <int NVB, bool HAS_ADD, bool WRITE_BANK, bool APPLY_OUT_NORM>
__global__ void attn_res_h7168_stream_kernel(
    const uint16_t*, const uint16_t*, uint16_t*, uint16_t*,
    const float*, const uint16_t*, uint16_t*,
    float, float, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t) {}

#endif

template <int NVB>
inline void dispatch_flags(
    hipStream_t stream,
    int T,
    const uint16_t* prefix_ptr,
    const uint16_t* addend_ptr,
    uint16_t* prefix_out_ptr,
    uint16_t* bank_ptr,
    const float* cw_ptr,
    const uint16_t* ow_ptr,
    uint16_t* out_ptr,
    float score_eps,
    float out_eps,
    int64_t stride_pm,
    int64_t stride_am,
    int64_t stride_om,
    int64_t stride_bm,
    int64_t stride_bb,
    int64_t stride_o,
    bool has_add,
    bool write_bank,
    bool apply_out_norm) {
  const int mask = (has_add ? 4 : 0) | (write_bank ? 2 : 0) | (apply_out_norm ? 1 : 0);
#define LAUNCH_CASE(M, A, W, N)                                                              \
  case M:                                                                                    \
    hipLaunchKernelGGL(                                                                      \
        (attn_res_h7168_stream_kernel<NVB, A, W, N>),                                        \
        dim3(static_cast<uint32_t>(T)),                                                      \
        dim3(448u),                                                                          \
        0,                                                                                   \
        stream,                                                                              \
        prefix_ptr, addend_ptr, prefix_out_ptr, bank_ptr, cw_ptr, ow_ptr, out_ptr,           \
        score_eps, out_eps, stride_pm, stride_am, stride_om, stride_bm, stride_bb, stride_o);\
    break
  switch (mask) {
    LAUNCH_CASE(0, false, false, false);
    LAUNCH_CASE(1, false, false, true);
    LAUNCH_CASE(2, false, true, false);
    LAUNCH_CASE(3, false, true, true);
    LAUNCH_CASE(4, true, false, false);
    LAUNCH_CASE(5, true, false, true);
    LAUNCH_CASE(6, true, true, false);
    LAUNCH_CASE(7, true, true, true);
  }
#undef LAUNCH_CASE
}

}  // namespace sglang::attn_res_gfx950

namespace sglang {

struct AttnResGfx950Kernel {
  static void run(
      const tvm::ffi::TensorView prefix_sum,
      const tvm::ffi::TensorView addend,
      const tvm::ffi::TensorView prefix_out,
      const tvm::ffi::TensorView bank,
      const tvm::ffi::TensorView cw,
      const tvm::ffi::TensorView ow,
      const tvm::ffi::TensorView out,
      const int64_t nvb,
      const double score_eps,
      const double out_eps,
      const bool has_add,
      const bool write_bank,
      const bool apply_out_norm) {
    using namespace host;
    using namespace attn_res_gfx950;

    const int64_t T = prefix_sum.size(0);
    const int64_t H = prefix_sum.size(1);
    RuntimeCheck(H == 7168, "attn_res_gfx950 requires H == 7168");
    RuntimeCheck(nvb >= 1 && nvb <= 8, "attn_res_gfx950 requires 1 <= nvb <= 8");
    if (T == 0) return;

    const auto stream = LaunchKernel::resolve_device(prefix_sum.device());
    const auto* p_ptr = static_cast<const uint16_t*>(prefix_sum.data_ptr());
    const auto* a_ptr = static_cast<const uint16_t*>(addend.data_ptr());
    auto* po_ptr = static_cast<uint16_t*>(prefix_out.data_ptr());
    auto* b_ptr = static_cast<uint16_t*>(bank.data_ptr());
    const auto* cw_ptr = static_cast<const float*>(cw.data_ptr());
    const auto* ow_ptr = static_cast<const uint16_t*>(ow.data_ptr());
    auto* o_ptr = static_cast<uint16_t*>(out.data_ptr());
    const float se = static_cast<float>(score_eps);
    const float oe = static_cast<float>(out_eps);
    const int64_t spm = prefix_sum.stride(0);
    const int64_t sam = addend.stride(0);
    const int64_t som = prefix_out.stride(0);
    const int64_t sbm = bank.stride(0);
    const int64_t sbb = bank.stride(1);
    const int64_t so = out.stride(0);

#define DISPATCH_NVB(K)                                                                        \
  case K:                                                                                      \
    dispatch_flags<K>(                                                                         \
        stream, static_cast<int>(T), p_ptr, a_ptr, po_ptr, b_ptr, cw_ptr, ow_ptr, o_ptr,       \
        se, oe, spm, sam, som, sbm, sbb, so, has_add, write_bank, apply_out_norm);             \
    break
    switch (nvb) {
      DISPATCH_NVB(1);
      DISPATCH_NVB(2);
      DISPATCH_NVB(3);
      DISPATCH_NVB(4);
      DISPATCH_NVB(5);
      DISPATCH_NVB(6);
      DISPATCH_NVB(7);
      DISPATCH_NVB(8);
    }
#undef DISPATCH_NVB
  }
};

}  // namespace sglang
