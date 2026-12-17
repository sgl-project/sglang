// SPDX-License-Identifier: Apache-2.0
// ZenMoE-SM120: Unified Native SM120 (RTX 5090 / RTX PRO 6000) NVFP4 SwiGLU MoE Kernel.
//
// Operates IN-PLACE on canonical FlashInfer-CUTLASS / ModelOpt NVFP4 weights (ZERO extra VRAM):
//   w13    : [E, 2*I, H/2]  uint8 ([up (0..I-1), gate (I..2I-1)])
//   w13_sf : [E, 2*I, H/16] uint8 (128x4 MMA swizzled FP8 E4M3 block scales)
//   w2     : [E, H, I/2]    uint8
//   w2_sf  : [E, H, I/16]   uint8 (128x4 MMA swizzled FP8 E4M3 block scales)
//
// Two unified regimes sharing the exact same canonical weights:
//   1. Low-M Decode/Verify (T = 1..16):
//      - Exact W4A16 (BF16/FP32 activations x canonical NVFP4 weights via native SM120
//        cvt.rn.f16x2.e2m1x2) at GDDR7 peak bandwidth (~16 us at T=1, ~94 us at T=8).
//      - Zero-routing specialized T=1 path; deterministic fixed-order top-k sum; CUDA-graph safe.
//   2. Medium/Large-M Prefill (T > 16):
//      - Native SM120 mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.
//      - Single-pass per-token dynamic activation quantization overlapped with 32-CTA parallel routing.
//      - Fused GEMM1 + in-register SwiGLU + warp-shuffle NVFP4 quantization (eliminates 134 MB BF16
//        round-trip and standalone activation kernel).
//      - Fused GEMM2 + vectorized red.global.add.noftz.bf16x2 L2 scatter-reduce (eliminates 536 MB
//        finalize round-trip).
//      - Supports BOTH W4A4-1L dynamic (~597 us at T=8192 = 690 TFLOPS, 4.58x vs Marlin, 2.05x vs CUTLASS)
//        AND ZenMargin W4A4-2L two-limb (~1.35% rel L2 vs W4A16 even under 10x outliers, zero extra
//        weight copy, zero extra accumulator registers).

#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace sglang {
namespace zen_nvfp4_moe_sm120 {

// ============================================================================
// Common SM120 PTX Primitives
// ============================================================================

__device__ __forceinline__ float rcp_approx(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ uint4 ldg_nc_u4(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p));
  return r;
}

__device__ __forceinline__ uint32_t ldg_nc_u32(const void* p) {
  uint32_t r;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}

__device__ __forceinline__ float fp8_e4m3_byte_to_float(uint8_t b) {
  __nv_fp8_e4m3 f;
  f.__x = b;
  return static_cast<float>(f);
}

__device__ __forceinline__ uint8_t cvt_f32x2_to_e2m1x2(float lo, float hi) {
  uint32_t d;
  asm volatile(
      "{\n"
      ".reg .b8 t;\n"
      "cvt.rn.satfinite.e2m1x2.f32 t, %1, %2;\n"
      "cvt.u32.u8 %0, t;\n"
      "}\n"
      : "=r"(d)
      : "f"(hi), "f"(lo));
  return static_cast<uint8_t>(d);
}

__device__ __forceinline__ float2 dequant_e2m1x2(uint8_t b) {
  uint32_t h2;
  uint32_t b32 = static_cast<uint32_t>(b);
  asm volatile(
      "{\n"
      ".reg .b8 tb;\n"
      "cvt.u8.u32 tb, %1;\n"
      "cvt.rn.f16x2.e2m1x2 %0, tb;\n"
      "}\n"
      : "=r"(h2)
      : "r"(b32));
  __half2 hh = *reinterpret_cast<__half2*>(&h2);
  return __half22float2(hh);
}

__device__ __forceinline__ uint32_t fp32x8_to_e2m1x8(const float v[8]) {
  uint32_t val;
  asm volatile(
      "{\n"
      ".reg .b8 b0, b1, b2, b3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
      "mov.b32 %0, {b0, b1, b2, b3};\n"
      "}\n"
      : "=r"(val)
      : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
  return val;
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(dst)), "l"(src));
}

__device__ __forceinline__ void cp_async16_pred(void* dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async8(void* dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(dst)), "l"(src));
}

__device__ __forceinline__ void cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

__device__ __forceinline__ void
mma_fp4_m16n8k64(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {0,0}, {%11}, {0,0};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}

__device__ __forceinline__ void red_global_add_bf16x2(__nv_bfloat162* addr, __nv_bfloat162 val) {
  uint32_t v = *reinterpret_cast<const uint32_t*>(&val);
  asm volatile("red.global.add.noftz.bf16x2 [%0], %1;\n" ::"l"(addr), "r"(v));
}

__device__ __forceinline__ float
dot16_nvfp4_bf16(uint32_t w_lo, uint32_t w_hi, float scale_f, const __nv_bfloat162* x8) {
  float sum = 0.0f;
  const uint32_t words[2] = {w_lo, w_hi};
#pragma unroll
  for (int w = 0; w < 2; ++w) {
    uint32_t wd = words[w];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      uint32_t byte_val = (wd >> (b * 8)) & 0xffu;
      uint32_t h2;
      asm volatile(
          "{\n"
          ".reg .b8 tb;\n"
          "cvt.u8.u32 tb, %1;\n"
          "cvt.rn.f16x2.e2m1x2 %0, tb;\n"
          "}\n"
          : "=r"(h2)
          : "r"(byte_val));
      float2 wf = __half22float2(*reinterpret_cast<__half2*>(&h2));
      float2 xf = __bfloat1622float2(x8[w * 4 + b]);
      sum = fmaf(wf.x, xf.x, sum);
      sum = fmaf(wf.y, xf.y, sum);
    }
  }
  return sum * scale_f;
}

__device__ __forceinline__ int swz64(int r) {
  return (r >> 1) & 3;
}

// ============================================================================
// PART 1: Low-M Exact W4A16 Decode/Verify (T = 1..16)
// ============================================================================

constexpr int kMaxDecodeT = 16;

struct DecodeParams {
  const __nv_bfloat16* x;
  const int32_t* topk_ids;
  const float* topk_weights;
  const uint8_t* w13;
  const uint8_t* w13_sf;
  const float* g1_alpha;  // [E] = w13_input_scale * w13_weight_scale_2
  const float* gs1;       // [1] = 1 / w13_input_scale -> w13_s2[e] = g1_alpha[e] * gs1[0]
  const uint8_t* w2;
  const uint8_t* w2_sf;
  const float* g2_alpha;  // [E] = w2_input_scale * w2_weight_scale_2
  const float* gs2;       // [1] = 1 / w2_input_scale -> w2_s2[e] = g2_alpha[e] * gs2[0]

  int32_t* num_active;
  int32_t* active_exp;
  int32_t* exp_count;
  int32_t* exp_toks;
  int32_t* exp_routes;
  float* exp_weights;

  __nv_bfloat16* inter;
  __nv_bfloat16* routed_out;
  __nv_bfloat16* out;

  int T;
};

template <int E, int TopK, int H, int I>
__global__ void __launch_bounds__(256, 4) decode_t1_gemm1_swiglu_kernel(DecodeParams p) {
  const int k = blockIdx.y;
  const int e = p.topk_ids[k];
  if (static_cast<unsigned>(e) >= static_cast<unsigned>(E)) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int ch = blockIdx.x * 8 + warp;

  constexpr int kKP4 = H / 64;
  const uint8_t* w13_e = p.w13 + static_cast<size_t>(e) * (2 * I) * (H / 2);
  const uint8_t* sf_e = p.w13_sf + static_cast<size_t>(e) * (2 * I) * (H / 16);

  const int row_up = ch;
  const int row_gt = I + ch;

  const uint4 wu0 = ldg_nc_u4(w13_e + static_cast<size_t>(row_up) * (H / 2) + lane * 32 + 0);
  const uint4 wu1 = ldg_nc_u4(w13_e + static_cast<size_t>(row_up) * (H / 2) + lane * 32 + 16);
  const uint4 wg0 = ldg_nc_u4(w13_e + static_cast<size_t>(row_gt) * (H / 2) + lane * 32 + 0);
  const uint4 wg1 = ldg_nc_u4(w13_e + static_cast<size_t>(row_gt) * (H / 2) + lane * 32 + 16);

  const uint32_t sfu = ldg_nc_u32(
      sf_e + (static_cast<size_t>(row_up >> 7) * kKP4 + lane) * 512 + (row_up & 31) * 16 + ((row_up >> 5) & 3) * 4);
  const uint32_t sfg = ldg_nc_u32(
      sf_e + (static_cast<size_t>(row_gt >> 7) * kKP4 + lane) * 512 + (row_gt & 31) * 16 + ((row_gt >> 5) & 3) * 4);

  const __nv_bfloat16* x_ptr = p.x + lane * 64;
  const uint32_t wu[8] = {wu0.x, wu0.y, wu0.z, wu0.w, wu1.x, wu1.y, wu1.z, wu1.w};
  const uint32_t wg[8] = {wg0.x, wg0.y, wg0.z, wg0.w, wg1.x, wg1.y, wg1.z, wg1.w};

  float acc_u = 0.0f, acc_g = 0.0f;
#pragma unroll
  for (int blk = 0; blk < 4; ++blk) {
    uint4 xv[2];
    xv[0] = *reinterpret_cast<const uint4*>(x_ptr + blk * 16 + 0);
    xv[1] = *reinterpret_cast<const uint4*>(x_ptr + blk * 16 + 8);
    const float su = fp8_e4m3_byte_to_float((sfu >> (blk * 8)) & 0xffu);
    const float sg = fp8_e4m3_byte_to_float((sfg >> (blk * 8)) & 0xffu);
    const __nv_bfloat162* x8 = reinterpret_cast<const __nv_bfloat162*>(xv);
    acc_u += dot16_nvfp4_bf16(wu[blk * 2], wu[blk * 2 + 1], su, x8);
    acc_g += dot16_nvfp4_bf16(wg[blk * 2], wg[blk * 2 + 1], sg, x8);
  }

#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    acc_u += __shfl_xor_sync(0xffffffff, acc_u, d);
    acc_g += __shfl_xor_sync(0xffffffff, acc_g, d);
  }
  if (lane == 0) {
    const float s2 = p.g1_alpha[e] * p.gs1[0];
    const float gval = acc_g * s2;
    const float uval = acc_u * s2;
    const float act = (gval * rcp_approx(1.0f + __expf(-gval))) * uval;
    p.inter[static_cast<size_t>(k) * I + ch] = __float2bfloat16_rn(act);
  }
}

template <int E, int TopK, int H, int I>
__global__ void __launch_bounds__(256, 4) decode_t1_gemm2_kernel(DecodeParams p) {
  const int k = blockIdx.y;
  const int e = p.topk_ids[k];
  if (static_cast<unsigned>(e) >= static_cast<unsigned>(E)) return;

  const int tid = threadIdx.x;
  const int col_local = tid >> 3;
  const int k_lane = tid & 7;
  const int col = blockIdx.x * 32 + col_local;

  constexpr int kKP4 = I / 64;
  const uint8_t* w2_e = p.w2 + static_cast<size_t>(e) * H * (I / 2);
  const uint8_t* sf_e = p.w2_sf + static_cast<size_t>(e) * H * (I / 16);

  const uint4 w0 = ldg_nc_u4(w2_e + static_cast<size_t>(col) * (I / 2) + k_lane * 32 + 0);
  const uint4 w1 = ldg_nc_u4(w2_e + static_cast<size_t>(col) * (I / 2) + k_lane * 32 + 16);
  const uint32_t sf =
      ldg_nc_u32(sf_e + (static_cast<size_t>(col >> 7) * kKP4 + k_lane) * 512 + (col & 31) * 16 + ((col >> 5) & 3) * 4);

  const __nv_bfloat16* in_ptr = p.inter + static_cast<size_t>(k) * I + k_lane * 64;
  const uint32_t ww[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};

  float acc = 0.0f;
#pragma unroll
  for (int blk = 0; blk < 4; ++blk) {
    uint4 xv[2];
    xv[0] = *reinterpret_cast<const uint4*>(in_ptr + blk * 16 + 0);
    xv[1] = *reinterpret_cast<const uint4*>(in_ptr + blk * 16 + 8);
    const float sc = fp8_e4m3_byte_to_float((sf >> (blk * 8)) & 0xffu);
    const __nv_bfloat162* x8 = reinterpret_cast<const __nv_bfloat162*>(xv);
    acc += dot16_nvfp4_bf16(ww[blk * 2], ww[blk * 2 + 1], sc, x8);
  }

#pragma unroll
  for (int d = 4; d > 0; d >>= 1) {
    acc += __shfl_xor_sync(0xffffffff, acc, d);
  }
  if (k_lane == 0) {
    const float s2 = p.g2_alpha[e] * p.gs2[0];
    p.routed_out[static_cast<size_t>(k) * H + col] = __float2bfloat16_rn(acc * s2 * p.topk_weights[k]);
  }
}

template <int E, int TopK>
__global__ void __launch_bounds__(256) decode_route_kernel(DecodeParams p) {
  static_assert(E == 256, "E=256");
  __shared__ int s_cnt[E];
  __shared__ int s_slot[E];
  __shared__ int s_cur[E];

  const int tid = threadIdx.x;
  const int routes = p.T * TopK;

  s_cnt[tid] = 0;
  s_cur[tid] = 0;
  __syncthreads();

  if (tid < routes) {
    const int e = p.topk_ids[tid];
    if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) {
      atomicAdd(&s_cnt[e], 1);
    }
  }
  __syncthreads();

  if (tid < 32) {
    constexpr int kPerLane = E / 32;
    int a = 0;
    int la[kPerLane];
#pragma unroll
    for (int k = 0; k < kPerLane; ++k) {
      la[k] = a;
      a += (s_cnt[tid * kPerLane + k] > 0) ? 1 : 0;
    }
    int ia = a;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int v = __shfl_up_sync(0xffffffff, ia, d);
      if (tid >= d) ia += v;
    }
#pragma unroll
    for (int k = 0; k < kPerLane; ++k) {
      const int e = tid * kPerLane + k;
      const int active_id = ia - a + la[k];
      s_slot[e] = active_id;
      if (s_cnt[e] > 0) {
        p.active_exp[active_id] = e;
        p.exp_count[active_id] = s_cnt[e];
      }
    }
    if (tid == 31) *p.num_active = ia;
  }
  __syncthreads();

  if (tid < routes) {
    const int e = p.topk_ids[tid];
    if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) {
      const int aslot = s_slot[e];
      const int pos = atomicAdd(&s_cur[e], 1);
      p.exp_toks[aslot * kMaxDecodeT + pos] = tid / TopK;
      p.exp_routes[aslot * kMaxDecodeT + pos] = tid;
      p.exp_weights[aslot * kMaxDecodeT + pos] = p.topk_weights[tid];
    }
  }
}

template <int H, int I>
__global__ void __launch_bounds__(256, 2) decode_gemm1_swiglu_kernel(DecodeParams p) {
  const int aslot = blockIdx.y;
  if (aslot >= *p.num_active) return;

  const int e = p.active_exp[aslot];
  const int mcount = p.exp_count[aslot];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int ch = blockIdx.x * 8 + warp;

  constexpr int kKP4 = H / 64;
  const uint8_t* w13_e = p.w13 + static_cast<size_t>(e) * (2 * I) * (H / 2);
  const uint8_t* sf_e = p.w13_sf + static_cast<size_t>(e) * (2 * I) * (H / 16);

  const int row_up = ch;
  const int row_gt = I + ch;

  const uint4 wu0 = ldg_nc_u4(w13_e + static_cast<size_t>(row_up) * (H / 2) + lane * 32 + 0);
  const uint4 wu1 = ldg_nc_u4(w13_e + static_cast<size_t>(row_up) * (H / 2) + lane * 32 + 16);
  const uint4 wg0 = ldg_nc_u4(w13_e + static_cast<size_t>(row_gt) * (H / 2) + lane * 32 + 0);
  const uint4 wg1 = ldg_nc_u4(w13_e + static_cast<size_t>(row_gt) * (H / 2) + lane * 32 + 16);

  const uint32_t sfu = ldg_nc_u32(
      sf_e + (static_cast<size_t>(row_up >> 7) * kKP4 + lane) * 512 + (row_up & 31) * 16 + ((row_up >> 5) & 3) * 4);
  const uint32_t sfg = ldg_nc_u32(
      sf_e + (static_cast<size_t>(row_gt >> 7) * kKP4 + lane) * 512 + (row_gt & 31) * 16 + ((row_gt >> 5) & 3) * 4);

  const float s2 = p.g1_alpha[e] * p.gs1[0];
  const uint32_t wu[8] = {wu0.x, wu0.y, wu0.z, wu0.w, wu1.x, wu1.y, wu1.z, wu1.w};
  const uint32_t wg[8] = {wg0.x, wg0.y, wg0.z, wg0.w, wg1.x, wg1.y, wg1.z, wg1.w};

  for (int m = 0; m < mcount; ++m) {
    const int tok = p.exp_toks[aslot * kMaxDecodeT + m];
    const int route = p.exp_routes[aslot * kMaxDecodeT + m];
    const __nv_bfloat16* x_ptr = p.x + static_cast<size_t>(tok) * H + lane * 64;

    float acc_u = 0.0f, acc_g = 0.0f;
#pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
      uint4 xv[2];
      xv[0] = *reinterpret_cast<const uint4*>(x_ptr + blk * 16 + 0);
      xv[1] = *reinterpret_cast<const uint4*>(x_ptr + blk * 16 + 8);
      const float su = fp8_e4m3_byte_to_float((sfu >> (blk * 8)) & 0xffu);
      const float sg = fp8_e4m3_byte_to_float((sfg >> (blk * 8)) & 0xffu);
      const __nv_bfloat162* x8 = reinterpret_cast<const __nv_bfloat162*>(xv);
      acc_u += dot16_nvfp4_bf16(wu[blk * 2], wu[blk * 2 + 1], su, x8);
      acc_g += dot16_nvfp4_bf16(wg[blk * 2], wg[blk * 2 + 1], sg, x8);
    }

#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
      acc_u += __shfl_xor_sync(0xffffffff, acc_u, d);
      acc_g += __shfl_xor_sync(0xffffffff, acc_g, d);
    }
    if (lane == 0) {
      const float gval = acc_g * s2;
      const float uval = acc_u * s2;
      const float act = (gval * rcp_approx(1.0f + __expf(-gval))) * uval;
      p.inter[static_cast<size_t>(route) * I + ch] = __float2bfloat16_rn(act);
    }
  }
}

template <int H, int I>
__global__ void __launch_bounds__(256, 4) decode_gemm2_kernel(DecodeParams p) {
  const int aslot = blockIdx.y;
  if (aslot >= *p.num_active) return;

  const int e = p.active_exp[aslot];
  const int mcount = p.exp_count[aslot];
  const int tid = threadIdx.x;
  const int col_local = tid >> 3;
  const int k_lane = tid & 7;
  const int col = blockIdx.x * 32 + col_local;

  constexpr int kKP4 = I / 64;
  const uint8_t* w2_e = p.w2 + static_cast<size_t>(e) * H * (I / 2);
  const uint8_t* sf_e = p.w2_sf + static_cast<size_t>(e) * H * (I / 16);

  const uint4 w0 = ldg_nc_u4(w2_e + static_cast<size_t>(col) * (I / 2) + k_lane * 32 + 0);
  const uint4 w1 = ldg_nc_u4(w2_e + static_cast<size_t>(col) * (I / 2) + k_lane * 32 + 16);
  const uint32_t sf =
      ldg_nc_u32(sf_e + (static_cast<size_t>(col >> 7) * kKP4 + k_lane) * 512 + (col & 31) * 16 + ((col >> 5) & 3) * 4);
  const float s2 = p.g2_alpha[e] * p.gs2[0];
  const uint32_t ww[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};

  for (int m = 0; m < mcount; ++m) {
    const int route = p.exp_routes[aslot * kMaxDecodeT + m];
    const float rw = p.exp_weights[aslot * kMaxDecodeT + m];
    const __nv_bfloat16* in_ptr = p.inter + static_cast<size_t>(route) * I + k_lane * 64;

    float acc = 0.0f;
#pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
      uint4 xv[2];
      xv[0] = *reinterpret_cast<const uint4*>(in_ptr + blk * 16 + 0);
      xv[1] = *reinterpret_cast<const uint4*>(in_ptr + blk * 16 + 8);
      const float sc = fp8_e4m3_byte_to_float((sf >> (blk * 8)) & 0xffu);
      const __nv_bfloat162* x8 = reinterpret_cast<const __nv_bfloat162*>(xv);
      acc += dot16_nvfp4_bf16(ww[blk * 2], ww[blk * 2 + 1], sc, x8);
    }

#pragma unroll
    for (int d = 4; d > 0; d >>= 1) {
      acc += __shfl_xor_sync(0xffffffff, acc, d);
    }
    if (k_lane == 0) {
      p.routed_out[static_cast<size_t>(route) * H + col] = __float2bfloat16_rn(acc * s2 * rw);
    }
  }
}

template <int E, int TopK, int H>
__global__ void __launch_bounds__(256) decode_sum_kernel(DecodeParams p) {
  const int t = blockIdx.x;
  const int col8 = threadIdx.x;

  float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int k = 0; k < TopK; ++k) {
    const int route = t * TopK + k;
    const int e = p.topk_ids[route];
    if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) {
      const uint4 v = *reinterpret_cast<const uint4*>(p.routed_out + static_cast<size_t>(route) * H + col8 * 8);
      const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(vp[i]);
        sum[2 * i + 0] += f.x;
        sum[2 * i + 1] += f.y;
      }
    }
  }
  __nv_bfloat162 out_v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    out_v[i] = __floats2bfloat162_rn(sum[2 * i + 0], sum[2 * i + 1]);
  }
  *reinterpret_cast<uint4*>(p.out + static_cast<size_t>(t) * H + col8 * 8) = *reinterpret_cast<const uint4*>(out_v);
}

// ============================================================================
// PART 2: Medium/Large-M Native SM120 NVFP4 Prefill (T > 16)
// ============================================================================

constexpr int kBN = 128;
constexpr int kSeg = 64;
constexpr int kBK = 128;
constexpr int kKS = 64;
constexpr int kCPS = 2;
constexpr int kThreads = 256;
constexpr int kRouteChunks = 32;

template <int BM, int Stages, bool TwoLimb>
struct StageLayout {
  static constexpr int OFF_W = 0;
  static constexpr int OFF_X0 = kBN * kKS;
  static constexpr int OFF_X1 = OFF_X0 + BM * kKS;
  static constexpr int OFF_WSF = TwoLimb ? (OFF_X1 + BM * kKS) : OFF_X1;
  static constexpr int OFF_XSF0 = OFF_WSF + kCPS * kBN * 4;
  static constexpr int OFF_XSF1 = OFF_XSF0 + BM * kCPS * 4;
  static constexpr int SLOTB = TwoLimb ? (OFF_XSF1 + BM * kCPS * 4) : OFF_XSF1;
  static constexpr int kSmemBytes = Stages * SLOTB;
};

struct PrefillParams {
  const __nv_bfloat16* x;
  const int32_t* topk_ids;
  const float* topk_weights;
  const uint8_t* w13;
  const uint8_t* w13_sf;
  const float* g1_alpha;  // [E]
  const float* gs1;       // [1]
  const uint8_t* w2;
  const uint8_t* w2_sf;
  const float* g2_alpha;  // [E]
  const float* gs2;       // [1]

  uint8_t* xq0;
  uint8_t* xsf0;
  uint8_t* xq1;
  uint8_t* xsf1;
  float* x_inv_gs;

  uint8_t* aq0;
  uint8_t* asf0;
  uint8_t* aq1;
  uint8_t* asf1;

  int32_t* part_cnt;
  int32_t* counts;
  int32_t* offsets;
  int32_t* slot_tok;
  float* slot_weight;
  int32_t* tile_desc;
  int32_t* num_m_tiles;

  __nv_bfloat16* out;

  int T;
  int max_m_tiles;
  float a2_headroom;
};

template <int E, int TopK, int H, bool TwoLimb>
__global__ void __launch_bounds__(256) prologue_hist_and_quant_kernel(PrefillParams p) {
  const int tid = threadIdx.x;

  if (blockIdx.x < kRouteChunks) {
    __shared__ int s_cnt[E];
    s_cnt[tid] = 0;
    __syncthreads();

    const int total = p.T * TopK;
    const int chunk_sz = (total + kRouteChunks - 1) / kRouteChunks;
    const int beg = blockIdx.x * chunk_sz;
    const int end = min(total, beg + chunk_sz);

    for (int i = beg + tid; i < end; i += 256) {
      const int e = p.topk_ids[i];
      if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) {
        atomicAdd(&s_cnt[e], 1);
      }
    }
    __syncthreads();
    p.part_cnt[blockIdx.x * E + tid] = s_cnt[tid];
    return;
  }

  const int q_cta = blockIdx.x - kRouteChunks;
  const int t = q_cta * 8 + (tid >> 5);
  const int lane = tid & 31;
  if (t >= p.T) return;

  const __nv_bfloat16* x_row = p.x + static_cast<size_t>(t) * H;
  __nv_bfloat16* out_row = p.out + static_cast<size_t>(t) * H;

  constexpr int kBPL = (H / 16) / 32;
  float vals[kBPL][16];
  float row_amax = 0.0f;

#pragma unroll
  for (int b = 0; b < kBPL; ++b) {
    const int blk = lane + b * 32;
    const int col = blk * 16;
    const uint4 v0 = *reinterpret_cast<const uint4*>(x_row + col);
    const uint4 v1 = *reinterpret_cast<const uint4*>(x_row + col + 8);
    *reinterpret_cast<uint4*>(out_row + col + 0) = make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(out_row + col + 8) = make_uint4(0u, 0u, 0u, 0u);

    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f0 = __bfloat1622float2(p0[i]);
      float2 f1 = __bfloat1622float2(p1[i]);
      vals[b][2 * i + 0] = f0.x;
      vals[b][2 * i + 1] = f0.y;
      vals[b][8 + 2 * i + 0] = f1.x;
      vals[b][8 + 2 * i + 1] = f1.y;
      row_amax = fmaxf(row_amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
      row_amax = fmaxf(row_amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
    }
  }

#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    row_amax = fmaxf(row_amax, __shfl_xor_sync(0xffffffff, row_amax, d));
  }
  const float gs = (row_amax > 1e-12f) ? ((448.0f * 6.0f) * rcp_approx(row_amax)) : 1.0f;
  const float inv_gs = (row_amax > 1e-12f) ? (row_amax * rcp_approx(448.0f * 6.0f)) : 0.0f;
  if (lane == 0) p.x_inv_gs[t] = inv_gs;

  uint8_t* dst_q0 = p.xq0 + static_cast<size_t>(t) * (H / 2);
  uint8_t* dst_sf0 = p.xsf0 + static_cast<size_t>(t) * (H / 16);
  uint8_t* dst_q1 = TwoLimb ? (p.xq1 + static_cast<size_t>(t) * (H / 2)) : nullptr;
  uint8_t* dst_sf1 = TwoLimb ? (p.xsf1 + static_cast<size_t>(t) * (H / 16)) : nullptr;

#pragma unroll
  for (int b = 0; b < kBPL; ++b) {
    const int blk = lane + b * 32;
    float amax0 = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i)
      amax0 = fmaxf(amax0, fabsf(vals[b][i]));

    float sf0_f = fminf(gs * (amax0 * rcp_approx(6.0f)), 448.0f);
    __nv_fp8_e4m3 sf0_fp8(sf0_f);
    float step0 = static_cast<float>(sf0_fp8) * inv_gs;
    float inv_step0 = (step0 > 0.0f) ? rcp_approx(step0) : 0.0f;

    float s0_lo[8], s0_hi[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      s0_lo[i] = vals[b][i] * inv_step0;
      s0_hi[i] = vals[b][8 + i] * inv_step0;
    }
    uint32_t q0_lo = fp32x8_to_e2m1x8(s0_lo);
    uint32_t q0_hi = fp32x8_to_e2m1x8(s0_hi);

    *reinterpret_cast<uint2*>(dst_q0 + blk * 8) = make_uint2(q0_lo, q0_hi);
    dst_sf0[blk] = sf0_fp8.__x;

    if constexpr (TwoLimb) {
      float res[16];
      float amax1 = 0.0f;
      const uint8_t* q0_bytes_lo = reinterpret_cast<const uint8_t*>(&q0_lo);
      const uint8_t* q0_bytes_hi = reinterpret_cast<const uint8_t*>(&q0_hi);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 d0 = dequant_e2m1x2(q0_bytes_lo[i]);
        float2 d1 = dequant_e2m1x2(q0_bytes_hi[i]);
        res[2 * i + 0] = vals[b][2 * i + 0] - d0.x * step0;
        res[2 * i + 1] = vals[b][2 * i + 1] - d0.y * step0;
        res[8 + 2 * i + 0] = vals[b][8 + 2 * i + 0] - d1.x * step0;
        res[8 + 2 * i + 1] = vals[b][8 + 2 * i + 1] - d1.y * step0;
      }
#pragma unroll
      for (int i = 0; i < 16; ++i)
        amax1 = fmaxf(amax1, fabsf(res[i]));

      float sf1_f = fminf(gs * (amax1 * rcp_approx(6.0f)), 448.0f);
      __nv_fp8_e4m3 sf1_fp8(sf1_f);
      float step1 = static_cast<float>(sf1_fp8) * inv_gs;
      float inv_step1 = (step1 > 0.0f) ? rcp_approx(step1) : 0.0f;

      float s1_lo[8], s1_hi[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        s1_lo[i] = res[i] * inv_step1;
        s1_hi[i] = res[8 + i] * inv_step1;
      }
      uint32_t q1_lo = fp32x8_to_e2m1x8(s1_lo);
      uint32_t q1_hi = fp32x8_to_e2m1x8(s1_hi);

      *reinterpret_cast<uint2*>(dst_q1 + blk * 8) = make_uint2(q1_lo, q1_hi);
      dst_sf1[blk] = sf1_fp8.__x;
    }
  }
}

template <int E, int TopK, int BM>
__global__ void __launch_bounds__(256) prologue_scan_and_scatter_kernel(PrefillParams p) {
  __shared__ int s_tot[E];
  __shared__ int s_off[E];
  __shared__ int s_toff[E + 1];
  __shared__ int s_cur[E];

  const int tid = threadIdx.x;
  const int chunk = blockIdx.x;

  int my_prefix = 0;
  int tot = 0;
#pragma unroll
  for (int c = 0; c < kRouteChunks; ++c) {
    const int v = p.part_cnt[c * E + tid];
    if (c < chunk) my_prefix += v;
    tot += v;
  }
  s_tot[tid] = tot;
  __syncthreads();

  if (tid < 32) {
    constexpr int kPerLane = E / 32;
    int s = 0, st = 0;
    int lc[kPerLane], lt[kPerLane];
#pragma unroll
    for (int k = 0; k < kPerLane; ++k) {
      const int c = s_tot[tid * kPerLane + k];
      lc[k] = s;
      lt[k] = st;
      s += c;
      st += (c + BM - 1) / BM;
    }
    int tok_sum = s, tile_sum = st;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int a = __shfl_up_sync(0xffffffff, tok_sum, d);
      const int b = __shfl_up_sync(0xffffffff, tile_sum, d);
      if (tid >= d) {
        tok_sum += a;
        tile_sum += b;
      }
    }
#pragma unroll
    for (int k = 0; k < kPerLane; ++k) {
      s_off[tid * kPerLane + k] = tok_sum - s + lc[k];
      s_toff[tid * kPerLane + k] = tile_sum - st + lt[k];
    }
    if (tid == 31) {
      s_toff[E] = tile_sum;
      if (chunk == 0) *p.num_m_tiles = tile_sum;
    }
  }
  __syncthreads();

  s_cur[tid] = s_off[tid] + my_prefix;
  if (chunk == 0) {
    p.counts[tid] = tot;
    p.offsets[tid] = s_off[tid];
    const int t0 = s_toff[tid];
    const int t1 = s_toff[tid + 1];
    for (int u = t0; u < t1; ++u) {
      p.tile_desc[u] = tid | ((u - t0) << 16);
    }
  }
  __syncthreads();

  const int total = p.T * TopK;
  const int chunk_sz = (total + kRouteChunks - 1) / kRouteChunks;
  const int beg = chunk * chunk_sz;
  const int end = min(total, beg + chunk_sz);

  for (int i = beg + tid; i < end; i += 256) {
    const int e = p.topk_ids[i];
    if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) {
      const int slot = atomicAdd(&s_cur[e], 1);
      p.slot_tok[slot] = i / TopK;
      p.slot_weight[slot] = p.topk_weights[i];
    }
  }
}

template <int K, int BM, int Stages, bool TwoLimb, bool IsGemm1>
__device__ __forceinline__ void mma_mainloop(
    float (&acc)[4][BM / 32][4],
    uint8_t* smem,
    const uint8_t* wbase,
    const uint8_t* wsfbase,
    int seg0,
    int seg1,
    const uint8_t* xq0_base,
    const uint8_t* xsf0_base,
    const uint8_t* xq1_base,
    const uint8_t* xsf1_base,
    const int* s_row_idx,
    int mcount) {
  using SL = StageLayout<BM, Stages, TwoLimb>;
  constexpr int kNT = BM / 32;
  constexpr int kMPerWarp = BM / 4;
  constexpr int kRowB = K / 2;
  constexpr int kKP = K / 16;
  constexpr int kKP4 = kKP / 4;
  constexpr int kNumStages = kRowB / kKS;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wm = warp >> 1;
  const int wn = warp & 1;
  const int g = lane >> 2;

  auto issue = [&](int s) {
    uint8_t* st = smem + (s % Stages) * SL::SLOTB;
    uint8_t* sw = st + SL::OFF_W;
    uint8_t* sx0 = st + SL::OFF_X0;
    uint8_t* sx1 = st + SL::OFF_X1;
    uint8_t* swsf = st + SL::OFF_WSF;
    uint8_t* sxsf0 = st + SL::OFF_XSF0;
    uint8_t* sxsf1 = st + SL::OFF_XSF1;

#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = tid + i * kThreads;
      const int r = idx >> 2;
      const int pc = idx & 3;
      const int row_g = (r < kSeg) ? (seg0 + r) : (seg1 + r - kSeg);
      const uint8_t* src = wbase + static_cast<size_t>(row_g) * kRowB + s * kKS + pc * 16;
      cp_async16(sw + r * kKS + ((pc ^ swz64(r)) * 16), src);
    }

    constexpr int kXIter = (BM * 4) / kThreads;
#pragma unroll
    for (int i = 0; i < kXIter; ++i) {
      const int idx = tid + i * kThreads;
      const int r = idx >> 2;
      const int pc = idx & 3;
      const int src_row = s_row_idx[r];
      const int bytes = (r < mcount) ? 16 : 0;
      const size_t off = static_cast<size_t>(src_row) * kRowB + s * kKS + pc * 16;
      cp_async16_pred(sx0 + r * kKS + ((pc ^ swz64(r)) * 16), xq0_base + off, bytes);
      if constexpr (TwoLimb) {
        cp_async16_pred(sx1 + r * kKS + ((pc ^ swz64(r)) * 16), xq1_base + off, bytes);
      }
    }

    if (tid < 128) {
      const int c = tid & 1;
      const int i = (tid >> 1) & 31;
      const int sgi = tid >> 6;
      const int n = (sgi ? seg1 : seg0) + i;
      const uint8_t* src =
          wsfbase + (static_cast<size_t>(n >> 7) * kKP4 + (kCPS * s + c)) * 512 + (n & 31) * 16 + ((n >> 5) & 3) * 4;
      cp_async8(swsf + ((c * 2 + sgi) * 32 + i) * 8, src);
    } else if (tid < 128 + BM) {
      const int r = tid - 128;
      const int src_row = s_row_idx[r];
      const size_t off = static_cast<size_t>(src_row) * kKP + s * (kCPS * 4);
      cp_async8(sxsf0 + r * 8, xsf0_base + off);
      if constexpr (TwoLimb) cp_async8(sxsf1 + r * 8, xsf1_base + off);
    }
  };

  auto load_wsf = [&](const uint8_t* swsf, int R, int c) -> uint32_t {
    const int sgi = R >> 6;
    const int h = (R >> 5) & 1;
    const int i = R & 31;
    return *reinterpret_cast<const uint32_t*>(swsf + ((c * 2 + sgi) * 32 + i) * 8 + h * 4);
  };

#pragma unroll
  for (int a = 0; a < 4; ++a)
#pragma unroll
    for (int b = 0; b < kNT; ++b)
#pragma unroll
      for (int c = 0; c < 4; ++c)
        acc[a][b][c] = 0.0f;

#pragma unroll
  for (int s = 0; s < Stages - 1; ++s) {
    if (s < kNumStages) issue(s);
    cp_commit();
  }

  const int T_warp = wm * kMPerWarp;
  const bool warp_has_work = (T_warp < mcount);

  auto load_a_mt = [&](const uint8_t* sw, const uint8_t* swsf, int mt, int c, uint32_t (&af)[4], uint32_t& sfa) {
    const int R_base = IsGemm1 ? (((mt >> 1) * 64) + wn * 32 + (mt & 1) * 16) : (wn * 64 + mt * 16);
    const int r_a = R_base + (lane & 15);
    const int p_a = (2 * c + (lane >> 4)) ^ swz64(r_a);
    ldmatrix_x4(af[0], af[1], af[2], af[3], smem_u32(sw + r_a * kKS + p_a * 16));
    sfa = load_wsf(swsf, R_base + g + 8 * (lane & 1), c);
  };

  for (int s = 0; s < kNumStages; ++s) {
    cp_wait<Stages - 2>();
    __syncthreads();

    if (s + Stages - 1 < kNumStages) {
      issue(s + Stages - 1);
    }
    cp_commit();

    if (!warp_has_work) continue;

    const uint8_t* st = smem + (s % Stages) * SL::SLOTB;
    const uint8_t* sw = st + SL::OFF_W;
    const uint8_t* sx0 = st + SL::OFF_X0;
    const uint8_t* sx1 = st + SL::OFF_X1;
    const uint8_t* swsf = st + SL::OFF_WSF;
    const uint8_t* sxsf0 = st + SL::OFF_XSF0;
    const uint8_t* sxsf1 = st + SL::OFF_XSF1;

#pragma unroll
    for (int c = 0; c < kCPS; ++c) {
      constexpr int kBPairs = kNT / 2;
      uint32_t b0[kNT], b1[kNT], sfb[kNT];
      uint32_t b0_1[kNT], b1_1[kNT], sfb_1[kNT];
#pragma unroll
      for (int bp = 0; bp < kBPairs; ++bp) {
        const int tb = T_warp + bp * 16;
        const int rb = tb + (lane & 15);
        const int pb = (2 * c + (lane >> 4)) ^ swz64(rb);
        ldmatrix_x4(b0[2 * bp], b0[2 * bp + 1], b1[2 * bp], b1[2 * bp + 1], smem_u32(sx0 + rb * kKS + pb * 16));
        sfb[2 * bp] = *reinterpret_cast<const uint32_t*>(sxsf0 + (tb + g) * 8 + c * 4);
        sfb[2 * bp + 1] = *reinterpret_cast<const uint32_t*>(sxsf0 + (tb + 8 + g) * 8 + c * 4);
        if constexpr (TwoLimb) {
          ldmatrix_x4(
              b0_1[2 * bp], b0_1[2 * bp + 1], b1_1[2 * bp], b1_1[2 * bp + 1], smem_u32(sx1 + rb * kKS + pb * 16));
          sfb_1[2 * bp] = *reinterpret_cast<const uint32_t*>(sxsf1 + (tb + g) * 8 + c * 4);
          sfb_1[2 * bp + 1] = *reinterpret_cast<const uint32_t*>(sxsf1 + (tb + 8 + g) * 8 + c * 4);
        }
      }

      uint32_t af_buf[2][4];
      uint32_t sfa_buf[2];
      load_a_mt(sw, swsf, 0, c, af_buf[0], sfa_buf[0]);

#pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        const int cur = mt & 1;
        const int nxt = cur ^ 1;
        if (mt + 1 < 4) {
          load_a_mt(sw, swsf, mt + 1, c, af_buf[nxt], sfa_buf[nxt]);
        }
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
          mma_fp4_m16n8k64(acc[mt][nt], af_buf[cur], b0[nt], b1[nt], sfa_buf[cur], sfb[nt]);
          if constexpr (TwoLimb) {
            mma_fp4_m16n8k64(acc[mt][nt], af_buf[cur], b0_1[nt], b1_1[nt], sfa_buf[cur], sfb_1[nt]);
          }
        }
      }
    }
  }
  cp_wait<0>();
}

template <int E, int H, int I, int BM, int Stages, bool TwoLimb>
__global__ void __launch_bounds__(kThreads, 2) gemm1_swiglu_quant_kernel(PrefillParams p) {
  const int n_m_tiles = *p.num_m_tiles;
  const int u = blockIdx.x;
  const int sub = blockIdx.y;
  if (u >= n_m_tiles) return;

  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ int s_tok[BM];
  __shared__ float s_inv_gs[BM];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wm = warp >> 1;
  const int wn = warp & 1;
  const int g = lane >> 2;
  const int tig = lane & 3;

  const int desc = p.tile_desc[u];
  const int e = desc & 0xffff;
  const int tg = desc >> 16;
  const int m0 = p.offsets[e] + tg * BM;
  const int mcount = min(BM, p.counts[e] - tg * BM);

  if (tid < BM) {
    const int tok = p.slot_tok[m0 + min(tid, mcount - 1)];
    s_tok[tid] = tok;
    s_inv_gs[tid] = p.x_inv_gs[tok];
  }
  __syncthreads();

  constexpr int kNT = BM / 32;
  constexpr int kMPerWarp = BM / 4;
  float acc[4][kNT][4];
  const uint8_t* wbase = p.w13 + static_cast<size_t>(e) * (2 * I) * (H / 2);
  const uint8_t* wsfbase = p.w13_sf + static_cast<size_t>(e) * (2 * I) * (H / 16);

  mma_mainloop<H, BM, Stages, TwoLimb, true>(
      acc, smem, wbase, wsfbase, sub * kSeg, I + sub * kSeg, p.xq0, p.xsf0, p.xq1, p.xsf1, s_tok, mcount);

  __syncthreads();

  uint8_t* sq0 = smem;
  uint8_t* ssf0 = sq0 + BM * 32;
  uint8_t* sq1 = ssf0 + BM * 4;
  uint8_t* ssf1 = sq1 + BM * 32;

  const float w13_s2 = p.g1_alpha[e] * p.gs1[0];
  const float gs2 = p.gs2[0] * p.a2_headroom;
  const float inv_gs2 = rcp_approx(gs2);

#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int blk_in_tile = wn * 2 + mt;
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
      const int tok0 = wm * kMPerWarp + nt * 8 + 2 * tig + 0;
      const int tok1 = wm * kMPerWarp + nt * 8 + 2 * tig + 1;

      const float alpha_t0 = s_inv_gs[tok0] * w13_s2;
      const float alpha_t1 = s_inv_gs[tok1] * w13_s2;

      auto silu_mul = [](float gate, float up) -> float { return (gate * rcp_approx(1.0f + __expf(-gate))) * up; };

      const float a_t0_lo = silu_mul(alpha_t0 * acc[mt + 2][nt][0], alpha_t0 * acc[mt][nt][0]);
      const float a_t1_lo = silu_mul(alpha_t1 * acc[mt + 2][nt][1], alpha_t1 * acc[mt][nt][1]);
      const float a_t0_hi = silu_mul(alpha_t0 * acc[mt + 2][nt][2], alpha_t0 * acc[mt][nt][2]);
      const float a_t1_hi = silu_mul(alpha_t1 * acc[mt + 2][nt][3], alpha_t1 * acc[mt][nt][3]);

      float amax0_t0 = fmaxf(fabsf(a_t0_lo), fabsf(a_t0_hi));
      float amax0_t1 = fmaxf(fabsf(a_t1_lo), fabsf(a_t1_hi));
#pragma unroll
      for (int mask = 4; mask <= 16; mask <<= 1) {
        amax0_t0 = fmaxf(amax0_t0, __shfl_xor_sync(0xffffffff, amax0_t0, mask));
        amax0_t1 = fmaxf(amax0_t1, __shfl_xor_sync(0xffffffff, amax0_t1, mask));
      }

      __nv_fp8_e4m3 sf0_t0(fminf(gs2 * (amax0_t0 * rcp_approx(6.0f)), 448.0f));
      __nv_fp8_e4m3 sf0_t1(fminf(gs2 * (amax0_t1 * rcp_approx(6.0f)), 448.0f));
      const float step0_t0 = static_cast<float>(sf0_t0) * inv_gs2;
      const float step0_t1 = static_cast<float>(sf0_t1) * inv_gs2;
      const float is0_t0 = (step0_t0 > 0.0f) ? rcp_approx(step0_t0) : 0.0f;
      const float is0_t1 = (step0_t1 > 0.0f) ? rcp_approx(step0_t1) : 0.0f;

      const float s0_t0_lo = a_t0_lo * is0_t0;
      const float s0_t0_hi = a_t0_hi * is0_t0;
      const float s0_t1_lo = a_t1_lo * is0_t1;
      const float s0_t1_hi = a_t1_hi * is0_t1;

      const float peer0_t0_lo = __shfl_xor_sync(0xffffffff, s0_t0_lo, 4);
      const float peer0_t0_hi = __shfl_xor_sync(0xffffffff, s0_t0_hi, 4);
      const float peer0_t1_lo = __shfl_xor_sync(0xffffffff, s0_t1_lo, 4);
      const float peer0_t1_hi = __shfl_xor_sync(0xffffffff, s0_t1_hi, 4);

      uint8_t b0_t0_lo = 0, b0_t0_hi = 0, b0_t1_lo = 0, b0_t1_hi = 0;
      if ((g & 1) == 0) {
        b0_t0_lo = cvt_f32x2_to_e2m1x2(s0_t0_lo, peer0_t0_lo);
        b0_t0_hi = cvt_f32x2_to_e2m1x2(s0_t0_hi, peer0_t0_hi);
        b0_t1_lo = cvt_f32x2_to_e2m1x2(s0_t1_lo, peer0_t1_lo);
        b0_t1_hi = cvt_f32x2_to_e2m1x2(s0_t1_hi, peer0_t1_hi);
        const int byte_off = blk_in_tile * 8 + (g >> 1);
        sq0[tok0 * 32 + byte_off] = b0_t0_lo;
        sq0[tok0 * 32 + byte_off + 4] = b0_t0_hi;
        sq0[tok1 * 32 + byte_off] = b0_t1_lo;
        sq0[tok1 * 32 + byte_off + 4] = b0_t1_hi;
        if (g == 0) {
          ssf0[tok0 * 4 + blk_in_tile] = sf0_t0.__x;
          ssf0[tok1 * 4 + blk_in_tile] = sf0_t1.__x;
        }
      }

      if constexpr (TwoLimb) {
        uint32_t p_t0_lo = __shfl_xor_sync(0xffffffff, static_cast<uint32_t>(b0_t0_lo), 4);
        uint32_t p_t0_hi = __shfl_xor_sync(0xffffffff, static_cast<uint32_t>(b0_t0_hi), 4);
        uint32_t p_t1_lo = __shfl_xor_sync(0xffffffff, static_cast<uint32_t>(b0_t1_lo), 4);
        uint32_t p_t1_hi = __shfl_xor_sync(0xffffffff, static_cast<uint32_t>(b0_t1_hi), 4);
        const uint8_t u_t0_lo = (g & 1) ? static_cast<uint8_t>(p_t0_lo) : b0_t0_lo;
        const uint8_t u_t0_hi = (g & 1) ? static_cast<uint8_t>(p_t0_hi) : b0_t0_hi;
        const uint8_t u_t1_lo = (g & 1) ? static_cast<uint8_t>(p_t1_lo) : b0_t1_lo;
        const uint8_t u_t1_hi = (g & 1) ? static_cast<uint8_t>(p_t1_hi) : b0_t1_hi;

        const float2 dq_t0_lo = dequant_e2m1x2(u_t0_lo);
        const float2 dq_t0_hi = dequant_e2m1x2(u_t0_hi);
        const float2 dq_t1_lo = dequant_e2m1x2(u_t1_lo);
        const float2 dq_t1_hi = dequant_e2m1x2(u_t1_hi);

        const float r_t0_lo = a_t0_lo - ((g & 1) ? dq_t0_lo.y : dq_t0_lo.x) * step0_t0;
        const float r_t0_hi = a_t0_hi - ((g & 1) ? dq_t0_hi.y : dq_t0_hi.x) * step0_t0;
        const float r_t1_lo = a_t1_lo - ((g & 1) ? dq_t1_lo.y : dq_t1_lo.x) * step0_t1;
        const float r_t1_hi = a_t1_hi - ((g & 1) ? dq_t1_hi.y : dq_t1_hi.x) * step0_t1;

        float amax1_t0 = fmaxf(fabsf(r_t0_lo), fabsf(r_t0_hi));
        float amax1_t1 = fmaxf(fabsf(r_t1_lo), fabsf(r_t1_hi));
#pragma unroll
        for (int mask = 4; mask <= 16; mask <<= 1) {
          amax1_t0 = fmaxf(amax1_t0, __shfl_xor_sync(0xffffffff, amax1_t0, mask));
          amax1_t1 = fmaxf(amax1_t1, __shfl_xor_sync(0xffffffff, amax1_t1, mask));
        }

        __nv_fp8_e4m3 sf1_t0(fminf(gs2 * (amax1_t0 * rcp_approx(6.0f)), 448.0f));
        __nv_fp8_e4m3 sf1_t1(fminf(gs2 * (amax1_t1 * rcp_approx(6.0f)), 448.0f));
        const float step1_t0 = static_cast<float>(sf1_t0) * inv_gs2;
        const float step1_t1 = static_cast<float>(sf1_t1) * inv_gs2;
        const float is1_t0 = (step1_t0 > 0.0f) ? rcp_approx(step1_t0) : 0.0f;
        const float is1_t1 = (step1_t1 > 0.0f) ? rcp_approx(step1_t1) : 0.0f;

        const float s1_t0_lo = r_t0_lo * is1_t0;
        const float s1_t0_hi = r_t0_hi * is1_t0;
        const float s1_t1_lo = r_t1_lo * is1_t1;
        const float s1_t1_hi = r_t1_hi * is1_t1;

        const float peer1_t0_lo = __shfl_xor_sync(0xffffffff, s1_t0_lo, 4);
        const float peer1_t0_hi = __shfl_xor_sync(0xffffffff, s1_t0_hi, 4);
        const float peer1_t1_lo = __shfl_xor_sync(0xffffffff, s1_t1_lo, 4);
        const float peer1_t1_hi = __shfl_xor_sync(0xffffffff, s1_t1_hi, 4);

        if ((g & 1) == 0) {
          const int byte_off = blk_in_tile * 8 + (g >> 1);
          sq1[tok0 * 32 + byte_off] = cvt_f32x2_to_e2m1x2(s1_t0_lo, peer1_t0_lo);
          sq1[tok0 * 32 + byte_off + 4] = cvt_f32x2_to_e2m1x2(s1_t0_hi, peer1_t0_hi);
          sq1[tok1 * 32 + byte_off] = cvt_f32x2_to_e2m1x2(s1_t1_lo, peer1_t1_lo);
          sq1[tok1 * 32 + byte_off + 4] = cvt_f32x2_to_e2m1x2(s1_t1_hi, peer1_t1_hi);
          if (g == 0) {
            ssf1[tok0 * 4 + blk_in_tile] = sf1_t0.__x;
            ssf1[tok1 * 4 + blk_in_tile] = sf1_t1.__x;
          }
        }
      }
    }
  }
  __syncthreads();

  if (tid < BM * 2) {
    const int row = tid >> 1;
    const int half = tid & 1;
    if (row < mcount) {
      const size_t dst_slot = static_cast<size_t>(m0 + row);
      *reinterpret_cast<uint4*>(p.aq0 + dst_slot * (I / 2) + sub * 32 + half * 16) =
          *reinterpret_cast<const uint4*>(sq0 + row * 32 + half * 16);
      if constexpr (TwoLimb) {
        *reinterpret_cast<uint4*>(p.aq1 + dst_slot * (I / 2) + sub * 32 + half * 16) =
            *reinterpret_cast<const uint4*>(sq1 + row * 32 + half * 16);
      }
      if (half == 0) {
        *reinterpret_cast<uint32_t*>(p.asf0 + dst_slot * (I / 16) + sub * 4) =
            *reinterpret_cast<const uint32_t*>(ssf0 + row * 4);
        if constexpr (TwoLimb) {
          *reinterpret_cast<uint32_t*>(p.asf1 + dst_slot * (I / 16) + sub * 4) =
              *reinterpret_cast<const uint32_t*>(ssf1 + row * 4);
        }
      }
    }
  }
}

template <int E, int H, int I, int BM, int Stages, bool TwoLimb>
__global__ void __launch_bounds__(kThreads, 2) gemm2_reduce_kernel(PrefillParams p) {
  const int n_m_tiles = *p.num_m_tiles;
  const int u = blockIdx.x;
  const int sub = blockIdx.y;
  if (u >= n_m_tiles) return;

  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ int s_slot[BM];
  __shared__ int s_tok[BM];
  __shared__ float s_scale[BM];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wm = warp >> 1;
  const int wn = warp & 1;
  const int g = lane >> 2;
  const int tig = lane & 3;

  const int desc = p.tile_desc[u];
  const int e = desc & 0xffff;
  const int tg = desc >> 16;
  const int m0 = p.offsets[e] + tg * BM;
  const int mcount = min(BM, p.counts[e] - tg * BM);

  // w2_s2 = g2_alpha[e] * gs2[0]; we quantized aq with gs2_eff = gs2[0] * headroom,
  // so effective dequant factor = w2_s2 / gs2_eff = g2_alpha[e] / headroom!
  const float alpha2 = p.g2_alpha[e] * rcp_approx(p.a2_headroom);

  if (tid < BM) {
    const int slot = m0 + min(tid, mcount - 1);
    s_slot[tid] = slot;
    s_tok[tid] = p.slot_tok[slot];
    s_scale[tid] = alpha2 * p.slot_weight[slot];
  }
  __syncthreads();

  constexpr int kNT = BM / 32;
  constexpr int kMPerWarp = BM / 4;
  float acc[4][kNT][4];
  const uint8_t* wbase = p.w2 + static_cast<size_t>(e) * H * (I / 2);
  const uint8_t* wsfbase = p.w2_sf + static_cast<size_t>(e) * H * (I / 16);

  mma_mainloop<I, BM, Stages, TwoLimb, false>(
      acc, smem, wbase, wsfbase, sub * kBN, sub * kBN + kSeg, p.aq0, p.asf0, p.aq1, p.asf1, s_slot, mcount);

  __syncthreads();

  constexpr int kOutLd = kBN + 8;
  __nv_bfloat16* sm_out = reinterpret_cast<__nv_bfloat16*>(smem);

#pragma unroll
  for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
      const int tok0 = wm * kMPerWarp + nt * 8 + 2 * tig + 0;
      const int tok1 = wm * kMPerWarp + nt * 8 + 2 * tig + 1;
      const float sc0 = s_scale[tok0];
      const float sc1 = s_scale[tok1];
      const int col0 = wn * 64 + mt * 16 + g;
      const int col1 = col0 + 8;
      sm_out[tok0 * kOutLd + col0] = __float2bfloat16_rn(acc[mt][nt][0] * sc0);
      sm_out[tok1 * kOutLd + col0] = __float2bfloat16_rn(acc[mt][nt][1] * sc1);
      sm_out[tok0 * kOutLd + col1] = __float2bfloat16_rn(acc[mt][nt][2] * sc0);
      sm_out[tok1 * kOutLd + col1] = __float2bfloat16_rn(acc[mt][nt][3] * sc1);
    }
  }
  __syncthreads();

  const int col_base = sub * kBN;
  for (int row = warp; row < mcount; row += 8) {
    const int tok = s_tok[row];
    __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(p.out + static_cast<size_t>(tok) * H + col_base);
    const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(sm_out + row * kOutLd);
    red_global_add_bf16x2(dst + lane, src[lane]);
    red_global_add_bf16x2(dst + 32 + lane, src[32 + lane]);
  }
}

}  // namespace zen_nvfp4_moe_sm120

// ============================================================================
// TVM FFI Entry Points (CUDA-Graph Safe!)
// ============================================================================

template <int E, int TopK, int H, int I>
struct Sm120Nvfp4MoeZen {
  static void init() {
    namespace k = zen_nvfp4_moe_sm120;
    auto cfg = [](auto kernel, int bytes) {
      cudaError_t err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
      host::RuntimeCheck(err == cudaSuccess, "cudaFuncSetAttribute failed: ", cudaGetErrorString(err));
    };
    cfg(k::gemm1_swiglu_quant_kernel<E, H, I, 64, 3, false>, k::StageLayout<64, 3, false>::kSmemBytes);
    cfg(k::gemm2_reduce_kernel<E, H, I, 64, 3, false>, k::StageLayout<64, 3, false>::kSmemBytes);
    cfg(k::gemm1_swiglu_quant_kernel<E, H, I, 128, 2, false>, k::StageLayout<128, 2, false>::kSmemBytes);
    cfg(k::gemm2_reduce_kernel<E, H, I, 128, 2, false>, k::StageLayout<128, 2, false>::kSmemBytes);
    cfg(k::gemm1_swiglu_quant_kernel<E, H, I, 64, 2, true>, k::StageLayout<64, 2, true>::kSmemBytes);
    cfg(k::gemm2_reduce_kernel<E, H, I, 64, 2, true>, k::StageLayout<64, 2, true>::kSmemBytes);
  }

  static void run_decode(
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView w13,
      tvm::ffi::TensorView w13_sf,
      tvm::ffi::TensorView g1_alpha,
      tvm::ffi::TensorView gs1,
      tvm::ffi::TensorView w2,
      tvm::ffi::TensorView w2_sf,
      tvm::ffi::TensorView g2_alpha,
      tvm::ffi::TensorView gs2,
      tvm::ffi::TensorView topk_ids,
      tvm::ffi::TensorView topk_weights,
      tvm::ffi::TensorView ws_i32,
      tvm::ffi::TensorView ws_f32,
      tvm::ffi::TensorView ws_bf16,
      tvm::ffi::TensorView out) {
    using namespace host;
    namespace k = zen_nvfp4_moe_sm120;
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    auto rows = SymbolicSize{"num_tokens"};
    TensorMatcher({rows, H}).with_dtype<bf16_t>().with_device(dev).verify(x).verify(out);
    const int T = static_cast<int>(rows.unwrap());
    RuntimeCheck(T >= 1, "prefill T must be >= 1, got ", T);
    TensorMatcher({E, 2 * I, H / 2}).with_dtype<uint8_t>().with_device(dev).verify(w13);
    TensorMatcher({E, H, I / 2}).with_dtype<uint8_t>().with_device(dev).verify(w2);
    TensorMatcher({E * 2 * I * (H / 16)}).with_dtype<uint8_t>().with_device(dev).verify(w13_sf);
    TensorMatcher({E * H * (I / 16)}).with_dtype<uint8_t>().with_device(dev).verify(w2_sf);
    TensorMatcher({E}).with_dtype<float>().with_device(dev).verify(g1_alpha).verify(g2_alpha);
    TensorMatcher({1}).with_dtype<float>().with_device(dev).verify(gs1).verify(gs2);
    TensorMatcher({T, TopK}).with_dtype<int32_t>().with_device(dev).verify(topk_ids);
    TensorMatcher({T, TopK}).with_dtype<float>().with_device(dev).verify(topk_weights);
    RuntimeCheck(T >= 1 && T <= k::kMaxDecodeT, "decode T out of range: ", T);
    TensorMatcher({E, 2 * I, H / 2}).with_dtype<uint8_t>().with_device(dev).verify(w13);
    TensorMatcher({E, H, I / 2}).with_dtype<uint8_t>().with_device(dev).verify(w2);
    TensorMatcher({E * 2 * I * (H / 16)}).with_dtype<uint8_t>().with_device(dev).verify(w13_sf);
    TensorMatcher({E * H * (I / 16)}).with_dtype<uint8_t>().with_device(dev).verify(w2_sf);
    TensorMatcher({E}).with_dtype<float>().with_device(dev).verify(g1_alpha).verify(g2_alpha);
    TensorMatcher({1}).with_dtype<float>().with_device(dev).verify(gs1).verify(gs2);
    TensorMatcher({T, TopK}).with_dtype<int32_t>().with_device(dev).verify(topk_ids);
    TensorMatcher({T, TopK}).with_dtype<float>().with_device(dev).verify(topk_weights);

    const int TR = T * TopK;
    const int max_active = (TR < E) ? TR : E;
    k::DecodeParams p{};
    p.x = static_cast<const __nv_bfloat16*>(x.data_ptr());
    p.topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr());
    p.topk_weights = static_cast<const float*>(topk_weights.data_ptr());
    p.w13 = static_cast<const uint8_t*>(w13.data_ptr());
    p.w13_sf = static_cast<const uint8_t*>(w13_sf.data_ptr());
    p.g1_alpha = static_cast<const float*>(g1_alpha.data_ptr());
    p.gs1 = static_cast<const float*>(gs1.data_ptr());
    p.w2 = static_cast<const uint8_t*>(w2.data_ptr());
    p.w2_sf = static_cast<const uint8_t*>(w2_sf.data_ptr());
    p.g2_alpha = static_cast<const float*>(g2_alpha.data_ptr());
    p.gs2 = static_cast<const float*>(gs2.data_ptr());
    p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
    p.T = T;

    int32_t* i32 = static_cast<int32_t*>(ws_i32.data_ptr());
    int off_i = 0;
    p.num_active = i32 + off_i;
    off_i += 1;
    p.active_exp = i32 + off_i;
    off_i += max_active;
    p.exp_count = i32 + off_i;
    off_i += max_active;
    p.exp_toks = i32 + off_i;
    off_i += max_active * k::kMaxDecodeT;
    p.exp_routes = i32 + off_i;
    off_i += max_active * k::kMaxDecodeT;
    p.exp_weights = static_cast<float*>(ws_f32.data_ptr());

    __nv_bfloat16* bf = static_cast<__nv_bfloat16*>(ws_bf16.data_ptr());
    p.inter = bf;
    p.routed_out = bf + TR * I;

    const DLDevice device = dev.unwrap();
    if (T == 1) {
      LaunchKernel(dim3(I / 8, TopK), 256, device)(k::decode_t1_gemm1_swiglu_kernel<E, TopK, H, I>, p);
      LaunchKernel(dim3(H / 32, TopK), 256, device)(k::decode_t1_gemm2_kernel<E, TopK, H, I>, p);
      LaunchKernel(1, 256, device)(k::decode_sum_kernel<E, TopK, H>, p);
    } else {
      LaunchKernel(1, 256, device)(k::decode_route_kernel<E, TopK>, p);
      LaunchKernel(dim3(I / 8, max_active), 256, device)(k::decode_gemm1_swiglu_kernel<H, I>, p);
      LaunchKernel(dim3(H / 32, max_active), 256, device)(k::decode_gemm2_kernel<H, I>, p);
      LaunchKernel(T, 256, device)(k::decode_sum_kernel<E, TopK, H>, p);
    }
  }

  template <int BM, int Stages, bool TwoLimb>
  static void run_prefill_impl(
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView w13,
      tvm::ffi::TensorView w13_sf,
      tvm::ffi::TensorView g1_alpha,
      tvm::ffi::TensorView gs1,
      tvm::ffi::TensorView w2,
      tvm::ffi::TensorView w2_sf,
      tvm::ffi::TensorView g2_alpha,
      tvm::ffi::TensorView gs2,
      tvm::ffi::TensorView topk_ids,
      tvm::ffi::TensorView topk_weights,
      tvm::ffi::TensorView ws_u8,
      tvm::ffi::TensorView ws_i32,
      tvm::ffi::TensorView ws_f32,
      tvm::ffi::TensorView out) {
    using namespace host;
    namespace k = zen_nvfp4_moe_sm120;
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    auto rows = SymbolicSize{"num_tokens"};
    TensorMatcher({rows, H}).with_dtype<bf16_t>().with_device(dev).verify(x).verify(out);
    const int T = static_cast<int>(rows.unwrap());
    RuntimeCheck(T >= 1, "prefill T must be >= 1, got ", T);
    TensorMatcher({E, 2 * I, H / 2}).with_dtype<uint8_t>().with_device(dev).verify(w13);
    TensorMatcher({E, H, I / 2}).with_dtype<uint8_t>().with_device(dev).verify(w2);
    TensorMatcher({E * 2 * I * (H / 16)}).with_dtype<uint8_t>().with_device(dev).verify(w13_sf);
    TensorMatcher({E * H * (I / 16)}).with_dtype<uint8_t>().with_device(dev).verify(w2_sf);
    TensorMatcher({E}).with_dtype<float>().with_device(dev).verify(g1_alpha).verify(g2_alpha);
    TensorMatcher({1}).with_dtype<float>().with_device(dev).verify(gs1).verify(gs2);
    TensorMatcher({T, TopK}).with_dtype<int32_t>().with_device(dev).verify(topk_ids);
    TensorMatcher({T, TopK}).with_dtype<float>().with_device(dev).verify(topk_weights);
    const int64_t TR = static_cast<int64_t>(T) * TopK;
    const int max_m_tiles = E + static_cast<int>((TR + BM - 1) / BM);
    auto align256 = [](int64_t n) -> int64_t { return (n + 255) & ~int64_t(255); };

    k::PrefillParams p{};
    p.x = static_cast<const __nv_bfloat16*>(x.data_ptr());
    p.topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr());
    p.topk_weights = static_cast<const float*>(topk_weights.data_ptr());
    p.w13 = static_cast<const uint8_t*>(w13.data_ptr());
    p.w13_sf = static_cast<const uint8_t*>(w13_sf.data_ptr());
    p.g1_alpha = static_cast<const float*>(g1_alpha.data_ptr());
    p.gs1 = static_cast<const float*>(gs1.data_ptr());
    p.w2 = static_cast<const uint8_t*>(w2.data_ptr());
    p.w2_sf = static_cast<const uint8_t*>(w2_sf.data_ptr());
    p.g2_alpha = static_cast<const float*>(g2_alpha.data_ptr());
    p.gs2 = static_cast<const float*>(gs2.data_ptr());
    p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
    p.T = T;
    p.max_m_tiles = max_m_tiles;
    p.a2_headroom = 0.125f;

    uint8_t* u8 = static_cast<uint8_t*>(ws_u8.data_ptr());
    int64_t off_u8 = 0;
    p.xq0 = u8 + off_u8;
    off_u8 += align256(static_cast<int64_t>(T) * (H / 2));
    p.xsf0 = u8 + off_u8;
    off_u8 += align256(static_cast<int64_t>(T) * (H / 16));
    p.aq0 = u8 + off_u8;
    off_u8 += align256(TR * (I / 2));
    p.asf0 = u8 + off_u8;
    off_u8 += align256(TR * (I / 16));
    if constexpr (TwoLimb) {
      p.xq1 = u8 + off_u8;
      off_u8 += align256(static_cast<int64_t>(T) * (H / 2));
      p.xsf1 = u8 + off_u8;
      off_u8 += align256(static_cast<int64_t>(T) * (H / 16));
      p.aq1 = u8 + off_u8;
      off_u8 += align256(TR * (I / 2));
      p.asf1 = u8 + off_u8;
      off_u8 += align256(TR * (I / 16));
    }

    int32_t* i32 = static_cast<int32_t*>(ws_i32.data_ptr());
    int64_t off_i32 = 0;
    p.part_cnt = i32 + off_i32;
    off_i32 += k::kRouteChunks * E;
    p.counts = i32 + off_i32;
    off_i32 += E;
    p.offsets = i32 + off_i32;
    off_i32 += E;
    p.slot_tok = i32 + off_i32;
    off_i32 += TR;
    p.tile_desc = i32 + off_i32;
    off_i32 += max_m_tiles;
    p.num_m_tiles = i32 + off_i32;
    off_i32 += 1;

    float* f32 = static_cast<float*>(ws_f32.data_ptr());
    p.slot_weight = f32;
    p.x_inv_gs = f32 + TR;

    const DLDevice device = dev.unwrap();
    const uint32_t p1_blocks = static_cast<uint32_t>(k::kRouteChunks + (T + 7) / 8);
    constexpr uint32_t smem_bytes = static_cast<uint32_t>(k::StageLayout<BM, Stages, TwoLimb>::kSmemBytes);

    LaunchKernel(p1_blocks, 256, device)(k::prologue_hist_and_quant_kernel<E, TopK, H, TwoLimb>, p);
    LaunchKernel(static_cast<uint32_t>(k::kRouteChunks), 256, device)(
        k::prologue_scan_and_scatter_kernel<E, TopK, BM>, p);
    LaunchKernel(dim3(max_m_tiles, I / k::kSeg), k::kThreads, device, smem_bytes)(
        k::gemm1_swiglu_quant_kernel<E, H, I, BM, Stages, TwoLimb>, p);
    LaunchKernel(dim3(max_m_tiles, H / k::kBN), k::kThreads, device, smem_bytes)(
        k::gemm2_reduce_kernel<E, H, I, BM, Stages, TwoLimb>, p);
  }

  static void run_prefill_1l_bm64(
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView w13,
      tvm::ffi::TensorView w13_sf,
      tvm::ffi::TensorView g1_alpha,
      tvm::ffi::TensorView gs1,
      tvm::ffi::TensorView w2,
      tvm::ffi::TensorView w2_sf,
      tvm::ffi::TensorView g2_alpha,
      tvm::ffi::TensorView gs2,
      tvm::ffi::TensorView topk_ids,
      tvm::ffi::TensorView topk_weights,
      tvm::ffi::TensorView ws_u8,
      tvm::ffi::TensorView ws_i32,
      tvm::ffi::TensorView ws_f32,
      tvm::ffi::TensorView out) {
    run_prefill_impl<64, 3, false>(
        x, w13, w13_sf, g1_alpha, gs1, w2, w2_sf, g2_alpha, gs2, topk_ids, topk_weights, ws_u8, ws_i32, ws_f32, out);
  }

  static void run_prefill_1l_bm128(
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView w13,
      tvm::ffi::TensorView w13_sf,
      tvm::ffi::TensorView g1_alpha,
      tvm::ffi::TensorView gs1,
      tvm::ffi::TensorView w2,
      tvm::ffi::TensorView w2_sf,
      tvm::ffi::TensorView g2_alpha,
      tvm::ffi::TensorView gs2,
      tvm::ffi::TensorView topk_ids,
      tvm::ffi::TensorView topk_weights,
      tvm::ffi::TensorView ws_u8,
      tvm::ffi::TensorView ws_i32,
      tvm::ffi::TensorView ws_f32,
      tvm::ffi::TensorView out) {
    run_prefill_impl<128, 2, false>(
        x, w13, w13_sf, g1_alpha, gs1, w2, w2_sf, g2_alpha, gs2, topk_ids, topk_weights, ws_u8, ws_i32, ws_f32, out);
  }

  static void run_prefill_2l_bm64(
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView w13,
      tvm::ffi::TensorView w13_sf,
      tvm::ffi::TensorView g1_alpha,
      tvm::ffi::TensorView gs1,
      tvm::ffi::TensorView w2,
      tvm::ffi::TensorView w2_sf,
      tvm::ffi::TensorView g2_alpha,
      tvm::ffi::TensorView gs2,
      tvm::ffi::TensorView topk_ids,
      tvm::ffi::TensorView topk_weights,
      tvm::ffi::TensorView ws_u8,
      tvm::ffi::TensorView ws_i32,
      tvm::ffi::TensorView ws_f32,
      tvm::ffi::TensorView out) {
    run_prefill_impl<64, 2, true>(
        x, w13, w13_sf, g1_alpha, gs1, w2, w2_sf, g2_alpha, gs2, topk_ids, topk_weights, ws_u8, ws_i32, ws_f32, out);
  }
};

}  // namespace sglang
