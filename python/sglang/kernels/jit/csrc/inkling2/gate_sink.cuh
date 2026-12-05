// SPDX-License-Identifier: Apache-2.0
// Attention output gate and sink, equal to the Triton _gate_sink_kernel in
// inkling2_attn.py: y = x * sigmoid(gate) * sigmoid(lse - sink), with x and lse read
// from padded head groups when PADDED_GROUP > GROUP.

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>

namespace sglang::inkling2_gate_sink {

constexpr int kVec = 4;
using Bits = uint2;

__device__ __forceinline__ float sigmoid(float x) {
  float e, r;
  float const t = __fmul_rn(-x, 1.4426950408889634f);
  asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(t));
  asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(__fadd_rn(e, 1.0f)));
  return r;
}

__device__ __forceinline__ float ex2_approx_ftz(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float rcp_approx_ftz(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

template <int H, int D, int GROUP, int PADDED_GROUP>
__global__ void __launch_bounds__(H* D / kVec) gate_sink_kernel(
    float const* __restrict__ x,
    __nv_bfloat16 const* __restrict__ gate,
    float const* __restrict__ lse,
    __nv_bfloat16 const* __restrict__ sink,
    __nv_bfloat16* __restrict__ y,
    int64_t sx,
    int64_t sg,
    int64_t sl0,
    int64_t sl1,
    int64_t ss) {
  int const row = blockIdx.x;
  int const col = threadIdx.x * kVec;
  int const head = col / D;
  int const source_head = head + (head / GROUP) * (PADDED_GROUP - GROUP);
  // The gate (qkvr projection) and sinks are written several kernels earlier.
  Bits const g = *reinterpret_cast<Bits const*>(gate + row * sg + col);
  float const s = __bfloat162float(sink[row * ss + head]);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");
  float const* xr = x + row * sx + source_head * D + col % D;
  float const scale = sigmoid(__fsub_rn(lse[row * sl0 + source_head * sl1], s));
  __nv_bfloat16 const* gh = reinterpret_cast<__nv_bfloat16 const*>(&g);
  alignas(8) __nv_bfloat16 out[kVec];
#pragma unroll
  for (int i = 0; i < kVec; ++i)
    out[i] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(xr[i], sigmoid(__bfloat162float(gh[i]))), scale));
  *reinterpret_cast<Bits*>(y + row * H * D + col) = *reinterpret_cast<Bits*>(out);
}

template <int H, int D, int GROUP, int PADDED_GROUP>
void run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView gate,
    tvm::ffi::TensorView lse,
    tvm::ffi::TensorView sink,
    tvm::ffi::TensorView y) {
  static_assert(D % kVec == 0 && H * D / kVec <= 1024);
  host::LaunchKernel(y.size(0), H * D / kVec, y.device())
      .enable_pdl(true)(
          gate_sink_kernel<H, D, GROUP, PADDED_GROUP>,
          static_cast<float const*>(x.data_ptr()),
          static_cast<__nv_bfloat16 const*>(gate.data_ptr()),
          static_cast<float const*>(lse.data_ptr()),
          static_cast<__nv_bfloat16 const*>(sink.data_ptr()),
          static_cast<__nv_bfloat16*>(y.data_ptr()),
          x.stride(0),
          gate.stride(0),
          lse.stride(0),
          lse.stride(1),
          sink.stride(0));
}

// Split-KV combine + gate + sink, bit-exact with Triton _combine_gate_sink_kernel.
// Uses 1 warp per (token, head) for D=128 (4 elements/lane via float4/uint2) and packs
// kHeadsPerCta heads per CTA so BS=64, H=6 launches 128 CTAs (1 full wave on H200).
// kSplitsMode: 1 (single-split SWA), 2 (2-split Global), 0 (generic runtime splits).
template <int H, int D, int kSplitsMode, bool kHasL>
__global__ void __launch_bounds__(((H % 3 == 0) ? 3 : ((H % 2 == 0) ? 2 : 1)) * 32, 4) combine_gate_sink_kernel(
    float const* __restrict__ o_partial,
    float const* __restrict__ m_partial,
    float const* __restrict__ l_partial,
    __nv_bfloat16 const* __restrict__ gate,
    __nv_bfloat16 const* __restrict__ sink,
    __nv_bfloat16* __restrict__ y,
    int32_t splits,
    int64_t tokens,
    int64_t sm0,
    int64_t smb,
    int64_t smi,
    int64_t smh,
    int64_t qlen,
    int64_t sg,
    int64_t ss) {
  static_assert(D == 128, "combine_gate_sink_kernel expects D == 128");
  constexpr int kHeadsPerCta = (H % 3 == 0) ? 3 : ((H % 2 == 0) ? 2 : 1);
  int64_t const row = static_cast<int64_t>(blockIdx.x);
  int32_t const warp = static_cast<int32_t>(threadIdx.x >> 5);
  int32_t const lane = static_cast<int32_t>(threadIdx.x & 31);
  int32_t const head = static_cast<int32_t>(blockIdx.y) * kHeadsPerCta + warp;
  int32_t const col = lane * kVec;

  // Gate and sinks were produced by kvqr several kernels earlier; prefetch before PDL wait.
  Bits const g_bits = *reinterpret_cast<Bits const*>(gate + row * sg + static_cast<int64_t>(head) * D + col);
  float const sink_val = __bfloat162float(sink[row * ss + head]);

  device::PDLWaitPrimary<true>();
  device::PDLTriggerSecondary<true>();

  float const kNegInf = __int_as_float(0xFF800000u);
  int64_t const bh = tokens * H;
  int64_t const stat = row * H + head;
  int64_t const m_stat = (row / qlen) * smb + (row % qlen) * smi + static_cast<int64_t>(head) * smh;

  float max_final = kNegInf;
  float total = 0.0f;
  float o0 = 0.0f;
  float o1 = 0.0f;
  float o2 = 0.0f;
  float o3 = 0.0f;

  if constexpr (kSplitsMode == 1) {
    (void)splits;
    (void)sm0;
    float const m0 = m_partial[m_stat];
    max_final = m0;
    if (m0 > kNegInf) {
      total = kHasL ? l_partial[stat] : 1.0f;
      float4 const po = *reinterpret_cast<float4 const*>(o_partial + stat * D + col);
      o0 = po.x;
      o1 = po.y;
      o2 = po.z;
      o3 = po.w;
    }
  } else if constexpr (kSplitsMode == 2) {
    (void)splits;
    float const m0 = m_partial[m_stat];
    float const m1 = m_partial[sm0 + m_stat];
    max_final = fmaxf(m0, m1);
    if (m0 > kNegInf) {
      float const corr = ex2_approx_ftz(__fmul_rn(__fsub_rn(m0, max_final), 1.4426950408889634f));
      float const ps = kHasL ? l_partial[stat] : 1.0f;
      float4 const po = *reinterpret_cast<float4 const*>(o_partial + stat * D + col);
      total = __fmaf_rn(corr, ps, total);
      o0 = __fmaf_rn(corr, po.x, o0);
      o1 = __fmaf_rn(corr, po.y, o1);
      o2 = __fmaf_rn(corr, po.z, o2);
      o3 = __fmaf_rn(corr, po.w, o3);
    }
    if (m1 > kNegInf) {
      float const corr = ex2_approx_ftz(__fmul_rn(__fsub_rn(m1, max_final), 1.4426950408889634f));
      float const ps = kHasL ? l_partial[bh + stat] : 1.0f;
      float4 const po = *reinterpret_cast<float4 const*>(o_partial + (bh + stat) * D + col);
      total = __fmaf_rn(corr, ps, total);
      o0 = __fmaf_rn(corr, po.x, o0);
      o1 = __fmaf_rn(corr, po.y, o1);
      o2 = __fmaf_rn(corr, po.z, o2);
      o3 = __fmaf_rn(corr, po.w, o3);
    }
  } else {
    for (int32_t s = 0; s < splits; ++s) {
      float const ms = m_partial[static_cast<int64_t>(s) * sm0 + m_stat];
      max_final = fmaxf(max_final, ms);
    }
    for (int32_t s = 0; s < splits; ++s) {
      float const ms = m_partial[static_cast<int64_t>(s) * sm0 + m_stat];
      if (ms > kNegInf) {
        float const corr = ex2_approx_ftz(__fmul_rn(__fsub_rn(ms, max_final), 1.4426950408889634f));
        int64_t const s_stat = static_cast<int64_t>(s) * bh + stat;
        float const ps = kHasL ? l_partial[s_stat] : 1.0f;
        float4 const po = *reinterpret_cast<float4 const*>(o_partial + s_stat * D + col);
        total = __fmaf_rn(corr, ps, total);
        o0 = __fmaf_rn(corr, po.x, o0);
        o1 = __fmaf_rn(corr, po.y, o1);
        o2 = __fmaf_rn(corr, po.z, o2);
        o3 = __fmaf_rn(corr, po.w, o3);
      }
    }
  }

  if (max_final > kNegInf) {
    float const inv_total = rcp_approx_ftz(total);
    o0 = __fmul_rn(o0, inv_total);
    o1 = __fmul_rn(o1, inv_total);
    o2 = __fmul_rn(o2, inv_total);
    o3 = __fmul_rn(o3, inv_total);
  }
  float const lse = __fadd_rn(max_final, logf(total));
  float const sink_scale = sigmoid(__fsub_rn(lse, sink_val));

  __nv_bfloat162 const g01 = *reinterpret_cast<__nv_bfloat162 const*>(&g_bits.x);
  __nv_bfloat162 const g23 = *reinterpret_cast<__nv_bfloat162 const*>(&g_bits.y);
  float2 const gf01 = __bfloat1622float2(g01);
  float2 const gf23 = __bfloat1622float2(g23);
  __nv_bfloat162 const p01 = __floats2bfloat162_rn(
      __fmul_rn(__fmul_rn(o0, sigmoid(gf01.x)), sink_scale), __fmul_rn(__fmul_rn(o1, sigmoid(gf01.y)), sink_scale));
  __nv_bfloat162 const p23 = __floats2bfloat162_rn(
      __fmul_rn(__fmul_rn(o2, sigmoid(gf23.x)), sink_scale), __fmul_rn(__fmul_rn(o3, sigmoid(gf23.y)), sink_scale));
  Bits out_bits;
  out_bits.x = *reinterpret_cast<uint32_t const*>(&p01);
  out_bits.y = *reinterpret_cast<uint32_t const*>(&p23);
  reinterpret_cast<Bits*>(y)[(row * H + head) * (D / kVec) + lane] = out_bits;
}

template <int H, int D, int kSplitsMode, bool kHasL>
void run_combine(
    tvm::ffi::TensorView o_partial,
    tvm::ffi::TensorView m_partial,
    tvm::ffi::TensorView l_partial,
    tvm::ffi::TensorView gate,
    tvm::ffi::TensorView sink,
    tvm::ffi::TensorView y,
    int64_t splits,
    int64_t qlen) {
  static_assert(D == 128);
  constexpr int kHeadsPerCta = (H % 3 == 0) ? 3 : ((H % 2 == 0) ? 2 : 1);
  int64_t const tokens = y.size(0);
  if (tokens == 0) return;
  dim3 const grid(static_cast<uint32_t>(tokens), static_cast<uint32_t>(H / kHeadsPerCta), 1u);
  host::LaunchKernel(grid, kHeadsPerCta * 32, y.device())
      .enable_pdl(true)(
          combine_gate_sink_kernel<H, D, kSplitsMode, kHasL>,
          static_cast<float const*>(o_partial.data_ptr()),
          static_cast<float const*>(m_partial.data_ptr()),
          static_cast<float const*>(l_partial.data_ptr()),
          static_cast<__nv_bfloat16 const*>(gate.data_ptr()),
          static_cast<__nv_bfloat16 const*>(sink.data_ptr()),
          static_cast<__nv_bfloat16*>(y.data_ptr()),
          static_cast<int32_t>(splits),
          tokens,
          m_partial.stride(0),
          m_partial.stride(1),
          m_partial.stride(2),
          m_partial.stride(3),
          qlen,
          gate.stride(0),
          sink.stride(0));
}

}  // namespace sglang::inkling2_gate_sink
