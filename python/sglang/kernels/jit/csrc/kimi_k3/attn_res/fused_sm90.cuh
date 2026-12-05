// Hopper (SM90) single-pass fused Attention Residual kernel for Kimi K3 (H=7168).
//
// Replaces the 4-5 kernel SM90 fallback chain (prefix_a + prefix_b, Triton
// _score_kernel, Triton _combine_kernel, RMSNorm, standalone bank.write) with
// one persistent PDL-enabled launch:
//   - 448 threads (14 warps, 16 bf16 elements = two 16B uint4 vectors/thread)
//   - Stages fp32 cw[7168] and bf16 ow[7168] once per CTA in 43.3 KB static SMEM
//   - __launch_bounds__(448, 2) -> 2 CTAs/SM = 896 threads/SM, 0 register spills
//   - 2-row chunked bank reads with single-sync warp reductions & online softmax
//   - L2-aware bank load policy: cached for decode (T <= 256), streaming (.cs)
//     for prefill (T >= 257)
//   - Optional fused pending residual add (prefix_a + prefix_b -> prefix_out)
//   - Optional fused bank snapshot write (bank[:, nvb, :] = prefix)
//   - Fused output RMSNorm

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace sglang {

namespace kimi_k3 {

static constexpr int kAttnResSM90Hidden = 7168;
static constexpr int kAttnResSM90Threads = 448;                     // 14 warps * 32 = 448; 448 * 16 = 7168
static constexpr int kAttnResSM90Warps = kAttnResSM90Threads / 32;  // 14

template <bool kStream>
SGL_DEVICE uint4 load_u4_bank(const uint4* ptr) {
  if constexpr (kStream) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
  } else {
    return *ptr;
  }
}

SGL_DEVICE void unpack_bf16x8_to_fp32(uint4 raw, float out[8]) {
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(p[i]);
    out[2 * i + 0] = f.x;
    out[2 * i + 1] = f.y;
  }
}

SGL_DEVICE uint4 pack_fp32_to_bf16x8(const float in[8]) {
  uint4 raw;
  __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    p[i] = __floats2bfloat162_rn(in[2 * i + 0], in[2 * i + 1]);
  }
  return raw;
}

SGL_DEVICE uint4 add_bf16x8_exact(uint4 a, uint4 b) {
  uint4 out;
  const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&a);
  const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&b);
  __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 fa = __bfloat1622float2(pa[i]);
    const float2 fb = __bfloat1622float2(pb[i]);
    po[i] = __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
  }
  return out;
}

SGL_DEVICE void accum_score_u4(uint4 raw, const float* __restrict__ cw8, float& sumsq, float& dot) {
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
  const float4 c0 = *reinterpret_cast<const float4*>(cw8);
  const float4 c1 = *reinterpret_cast<const float4*>(cw8 + 4);
  float2 f0 = __bfloat1622float2(p[0]);
  float2 f1 = __bfloat1622float2(p[1]);
  float2 f2 = __bfloat1622float2(p[2]);
  float2 f3 = __bfloat1622float2(p[3]);
  sumsq = fmaf(f0.x, f0.x, sumsq);
  sumsq = fmaf(f0.y, f0.y, sumsq);
  sumsq = fmaf(f1.x, f1.x, sumsq);
  sumsq = fmaf(f1.y, f1.y, sumsq);
  sumsq = fmaf(f2.x, f2.x, sumsq);
  sumsq = fmaf(f2.y, f2.y, sumsq);
  sumsq = fmaf(f3.x, f3.x, sumsq);
  sumsq = fmaf(f3.y, f3.y, sumsq);
  dot = fmaf(f0.x, c0.x, dot);
  dot = fmaf(f0.y, c0.y, dot);
  dot = fmaf(f1.x, c0.z, dot);
  dot = fmaf(f1.y, c0.w, dot);
  dot = fmaf(f2.x, c1.x, dot);
  dot = fmaf(f2.y, c1.y, dot);
  dot = fmaf(f3.x, c1.z, dot);
  dot = fmaf(f3.y, c1.w, dot);
}

SGL_DEVICE void fold_u4_first(uint4 raw, float acc[8]) {
  unpack_bf16x8_to_fp32(raw, acc);
}

SGL_DEVICE void fold_u4_online(uint4 raw, float alpha, float w, float acc[8]) {
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(p[i]);
    acc[2 * i + 0] = fmaf(w, f.x, acc[2 * i + 0] * alpha);
    acc[2 * i + 1] = fmaf(w, f.y, acc[2 * i + 1] * alpha);
  }
}

SGL_DEVICE void reduce_pair_sum(float v0, float v1, float s_red[4][16], float& out0, float& out1) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const float w0 = device::warp::reduce_sum(v0);
  const float w1 = device::warp::reduce_sum(v1);
  if (lane == 0) {
    s_red[0][warp] = w0;
    s_red[1][warp] = w1;
  }
  __syncthreads();
  if (warp == 0) {
    float b0 = (lane < kAttnResSM90Warps) ? s_red[0][lane] : 0.0f;
    float b1 = (lane < kAttnResSM90Warps) ? s_red[1][lane] : 0.0f;
    b0 = device::warp::reduce_sum(b0);
    b1 = device::warp::reduce_sum(b1);
    if (lane == 0) {
      s_red[0][0] = b0;
      s_red[1][0] = b1;
    }
  }
  __syncthreads();
  out0 = s_red[0][0];
  out1 = s_red[1][0];
}

SGL_DEVICE void reduce_quad_sum(
    float v0, float v1, float v2, float v3, float s_red[4][16], float& out0, float& out1, float& out2, float& out3) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const float w0 = device::warp::reduce_sum(v0);
  const float w1 = device::warp::reduce_sum(v1);
  const float w2 = device::warp::reduce_sum(v2);
  const float w3 = device::warp::reduce_sum(v3);
  if (lane == 0) {
    s_red[0][warp] = w0;
    s_red[1][warp] = w1;
    s_red[2][warp] = w2;
    s_red[3][warp] = w3;
  }
  __syncthreads();
  if (warp == 0) {
    float b0 = (lane < kAttnResSM90Warps) ? s_red[0][lane] : 0.0f;
    float b1 = (lane < kAttnResSM90Warps) ? s_red[1][lane] : 0.0f;
    float b2 = (lane < kAttnResSM90Warps) ? s_red[2][lane] : 0.0f;
    float b3 = (lane < kAttnResSM90Warps) ? s_red[3][lane] : 0.0f;
    b0 = device::warp::reduce_sum(b0);
    b1 = device::warp::reduce_sum(b1);
    b2 = device::warp::reduce_sum(b2);
    b3 = device::warp::reduce_sum(b3);
    if (lane == 0) {
      s_red[0][0] = b0;
      s_red[1][0] = b1;
      s_red[2][0] = b2;
      s_red[3][0] = b3;
    }
  }
  __syncthreads();
  out0 = s_red[0][0];
  out1 = s_red[1][0];
  out2 = s_red[2][0];
  out3 = s_red[3][0];
}

SGL_DEVICE float reduce_single_sum(float v0, float s_red[4][16]) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const float w0 = device::warp::reduce_sum(v0);
  if (lane == 0) {
    s_red[0][warp] = w0;
  }
  __syncthreads();
  if (warp == 0) {
    float b0 = (lane < kAttnResSM90Warps) ? s_red[0][lane] : 0.0f;
    b0 = device::warp::reduce_sum(b0);
    if (lane == 0) {
      s_red[0][0] = b0;
    }
  }
  __syncthreads();
  return s_red[0][0];
}

template <int kHidden, bool kUsePDL, bool kStreamBank, bool kHasAdd>
__global__ __launch_bounds__(kAttnResSM90Threads, 2) void attn_res_fused_sm90_kernel(
    const bf16_t* __restrict__ prefix_a,
    const bf16_t* __restrict__ prefix_b,
    bf16_t* __restrict__ prefix_out,
    bf16_t* __restrict__ bank,
    const float* __restrict__ cw,
    const bf16_t* __restrict__ ow,
    bf16_t* __restrict__ out,
    int64_t num_tokens,
    int64_t prefix_a_stride,
    int64_t prefix_b_stride,
    int64_t prefix_out_stride,
    int64_t bank_stride_t,
    int64_t bank_stride_b,
    int64_t out_stride,
    int nvb,
    float eps,
    bool write_prefix) {
  static_assert(kHidden == kAttnResSM90Hidden, "attn_res_fused_sm90_kernel requires H=7168");

  alignas(16) __shared__ float s_cw[kHidden];
  alignas(16) __shared__ bf16_t s_ow[kHidden];
  alignas(16) __shared__ float s_red[4][16];

  const int tid = threadIdx.x;
  const int h0 = tid * 8;                          // first 8-element vector: [0..3583]
  const int h1 = (tid + kAttnResSM90Threads) * 8;  // second 8-element vector: [3584..7167]
  constexpr float kInvH = 1.0f / static_cast<float>(kHidden);

  // Stage cw (fp32) and ow (bf16) once per CTA while PDL waits for primary inputs.
  *reinterpret_cast<float4*>(s_cw + h0) = *reinterpret_cast<const float4*>(cw + h0);
  *reinterpret_cast<float4*>(s_cw + h0 + 4) = *reinterpret_cast<const float4*>(cw + h0 + 4);
  *reinterpret_cast<float4*>(s_cw + h1) = *reinterpret_cast<const float4*>(cw + h1);
  *reinterpret_cast<float4*>(s_cw + h1 + 4) = *reinterpret_cast<const float4*>(cw + h1 + 4);
  *reinterpret_cast<uint4*>(s_ow + h0) = *reinterpret_cast<const uint4*>(ow + h0);
  *reinterpret_cast<uint4*>(s_ow + h1) = *reinterpret_cast<const uint4*>(ow + h1);
  __syncthreads();

  device::PDLWaitPrimary<kUsePDL>();

  for (int64_t t = blockIdx.x; t < num_tokens; t += gridDim.x) {
    float acc0[8];
    float acc1[8];
    float m = 0.0f;
    float l = 0.0f;
    bool has_acc = false;

    const bf16_t* bank_t = bank + t * bank_stride_t;

    // 2-row chunked loop over frozen bank snapshots [0, nvb).
    int j = 0;
    for (; j + 1 < nvb; j += 2) {
      const bf16_t* row_a = bank_t + static_cast<int64_t>(j) * bank_stride_b;
      const bf16_t* row_b = bank_t + static_cast<int64_t>(j + 1) * bank_stride_b;

      const uint4 va0 = load_u4_bank<kStreamBank>(reinterpret_cast<const uint4*>(row_a + h0));
      const uint4 va1 = load_u4_bank<kStreamBank>(reinterpret_cast<const uint4*>(row_a + h1));
      const uint4 vb0 = load_u4_bank<kStreamBank>(reinterpret_cast<const uint4*>(row_b + h0));
      const uint4 vb1 = load_u4_bank<kStreamBank>(reinterpret_cast<const uint4*>(row_b + h1));

      float ss_a = 0.0f, dt_a = 0.0f;
      accum_score_u4(va0, s_cw + h0, ss_a, dt_a);
      accum_score_u4(va1, s_cw + h1, ss_a, dt_a);

      float ss_b = 0.0f, dt_b = 0.0f;
      accum_score_u4(vb0, s_cw + h0, ss_b, dt_b);
      accum_score_u4(vb1, s_cw + h1, ss_b, dt_b);

      float sumsq_a, dot_a, sumsq_b, dot_b;
      reduce_quad_sum(ss_a, dt_a, ss_b, dt_b, s_red, sumsq_a, dot_a, sumsq_b, dot_b);

      const float score_a = dot_a * rsqrtf(sumsq_a * kInvH + eps);
      const float score_b = dot_b * rsqrtf(sumsq_b * kInvH + eps);

      if (!has_acc) {
        m = score_a;
        l = 1.0f;
        fold_u4_first(va0, acc0);
        fold_u4_first(va1, acc1);
        has_acc = true;
      } else {
        const float m_new = fmaxf(m, score_a);
        const float alpha = __expf(m - m_new);
        const float wa = __expf(score_a - m_new);
        l = l * alpha + wa;
        m = m_new;
        fold_u4_online(va0, alpha, wa, acc0);
        fold_u4_online(va1, alpha, wa, acc1);
      }

      {
        const float m_new = fmaxf(m, score_b);
        const float alpha = __expf(m - m_new);
        const float wb = __expf(score_b - m_new);
        l = l * alpha + wb;
        m = m_new;
        fold_u4_online(vb0, alpha, wb, acc0);
        fold_u4_online(vb1, alpha, wb, acc1);
      }
    }

    // Odd trailing bank row (when nvb is odd).
    if (j < nvb) {
      const bf16_t* row_a = bank_t + static_cast<int64_t>(j) * bank_stride_b;
      const uint4 va0 = load_u4_bank<kStreamBank>(reinterpret_cast<const uint4*>(row_a + h0));
      const uint4 va1 = load_u4_bank<kStreamBank>(reinterpret_cast<const uint4*>(row_a + h1));

      float ss_a = 0.0f, dt_a = 0.0f;
      accum_score_u4(va0, s_cw + h0, ss_a, dt_a);
      accum_score_u4(va1, s_cw + h1, ss_a, dt_a);

      float sumsq_a, dot_a;
      reduce_pair_sum(ss_a, dt_a, s_red, sumsq_a, dot_a);

      const float score_a = dot_a * rsqrtf(sumsq_a * kInvH + eps);
      if (!has_acc) {
        m = score_a;
        l = 1.0f;
        fold_u4_first(va0, acc0);
        fold_u4_first(va1, acc1);
        has_acc = true;
      } else {
        const float m_new = fmaxf(m, score_a);
        const float alpha = __expf(m - m_new);
        const float wa = __expf(score_a - m_new);
        l = l * alpha + wa;
        m = m_new;
        fold_u4_online(va0, alpha, wa, acc0);
        fold_u4_online(va1, alpha, wa, acc1);
      }
    }

    // Current running prefix row (index nvb), with optional fused add + bank write.
    uint4 vp0, vp1;
    if constexpr (kHasAdd) {
      const bf16_t* pa = prefix_a + t * prefix_a_stride;
      const bf16_t* pb = prefix_b + t * prefix_b_stride;
      const uint4 a0 = *reinterpret_cast<const uint4*>(pa + h0);
      const uint4 a1 = *reinterpret_cast<const uint4*>(pa + h1);
      const uint4 b0 = *reinterpret_cast<const uint4*>(pb + h0);
      const uint4 b1 = *reinterpret_cast<const uint4*>(pb + h1);
      vp0 = add_bf16x8_exact(a0, b0);
      vp1 = add_bf16x8_exact(a1, b1);
      bf16_t* po = prefix_out + t * prefix_out_stride;
      *reinterpret_cast<uint4*>(po + h0) = vp0;
      *reinterpret_cast<uint4*>(po + h1) = vp1;
    } else {
      const bf16_t* pa = prefix_a + t * prefix_a_stride;
      vp0 = *reinterpret_cast<const uint4*>(pa + h0);
      vp1 = *reinterpret_cast<const uint4*>(pa + h1);
    }

    if (write_prefix) {
      bf16_t* bank_dst = bank + t * bank_stride_t + static_cast<int64_t>(nvb) * bank_stride_b;
      *reinterpret_cast<uint4*>(bank_dst + h0) = vp0;
      *reinterpret_cast<uint4*>(bank_dst + h1) = vp1;
    }

    {
      float ss_p = 0.0f, dt_p = 0.0f;
      accum_score_u4(vp0, s_cw + h0, ss_p, dt_p);
      accum_score_u4(vp1, s_cw + h1, ss_p, dt_p);

      float sumsq_p, dot_p;
      reduce_pair_sum(ss_p, dt_p, s_red, sumsq_p, dot_p);

      const float score_p = dot_p * rsqrtf(sumsq_p * kInvH + eps);
      if (!has_acc) {
        m = score_p;
        l = 1.0f;
        fold_u4_first(vp0, acc0);
        fold_u4_first(vp1, acc1);
      } else {
        const float m_new = fmaxf(m, score_p);
        const float alpha = __expf(m - m_new);
        const float wp = __expf(score_p - m_new);
        l = l * alpha + wp;
        fold_u4_online(vp0, alpha, wp, acc0);
        fold_u4_online(vp1, alpha, wp, acc1);
      }
    }

    // Finalize weighted average + fused output RMSNorm.
    const float inv_l = 1.0f / l;
    float ss_out = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc0[i] *= inv_l;
      acc1[i] *= inv_l;
      ss_out = fmaf(acc0[i], acc0[i], ss_out);
      ss_out = fmaf(acc1[i], acc1[i], ss_out);
    }
    const float sumsq_out = reduce_single_sum(ss_out, s_red);
    const float rrms_out = rsqrtf(sumsq_out * kInvH + eps);

    const uint4 ow0_raw = *reinterpret_cast<const uint4*>(s_ow + h0);
    const uint4 ow1_raw = *reinterpret_cast<const uint4*>(s_ow + h1);
    const __nv_bfloat162* ow0_p = reinterpret_cast<const __nv_bfloat162*>(&ow0_raw);
    const __nv_bfloat162* ow1_p = reinterpret_cast<const __nv_bfloat162*>(&ow1_raw);

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 w0 = __bfloat1622float2(ow0_p[i]);
      const float2 w1 = __bfloat1622float2(ow1_p[i]);
      acc0[2 * i + 0] = acc0[2 * i + 0] * rrms_out * w0.x;
      acc0[2 * i + 1] = acc0[2 * i + 1] * rrms_out * w0.y;
      acc1[2 * i + 0] = acc1[2 * i + 0] * rrms_out * w1.x;
      acc1[2 * i + 1] = acc1[2 * i + 1] * rrms_out * w1.y;
    }

    if (t + gridDim.x >= num_tokens) {
      device::PDLTriggerSecondary<kUsePDL>();
    }

    bf16_t* out_t = out + t * out_stride;
    *reinterpret_cast<uint4*>(out_t + h0) = pack_fp32_to_bf16x8(acc0);
    *reinterpret_cast<uint4*>(out_t + h1) = pack_fp32_to_bf16x8(acc1);
  }
}

}  // namespace kimi_k3

template <int kHidden, bool kUsePDL>
struct AttnResFusedSM90Kernel {
  static_assert(kHidden == kimi_k3::kAttnResSM90Hidden, "AttnResFusedSM90Kernel requires H=7168");

  static void launch_impl(
      const tvm::ffi::TensorView prefix_a,
      const tvm::ffi::TensorView* prefix_b,
      const tvm::ffi::TensorView* prefix_out,
      const tvm::ffi::TensorView bank,
      const tvm::ffi::TensorView cw,
      const tvm::ffi::TensorView ow,
      const tvm::ffi::TensorView out,
      int64_t nvb,
      double eps,
      bool write_prefix) {
    using namespace host;

    auto T = SymbolicSize{"num_tokens"};
    auto NB = SymbolicSize{"num_blocks"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({T, kHidden}).with_dtype<bf16_t>().with_device(device_).with_strides({-1, 1}).verify(prefix_a);
    TensorMatcher({T, NB, kHidden}).with_dtype<bf16_t>().with_device(device_).with_strides({-1, -1, 1}).verify(bank);
    TensorMatcher({kHidden}).with_dtype<fp32_t>().with_device(device_).verify(cw);
    TensorMatcher({kHidden}).with_dtype<bf16_t>().with_device(device_).verify(ow);
    TensorMatcher({T, kHidden}).with_dtype<bf16_t>().with_device(device_).with_strides({-1, 1}).verify(out);

    const int64_t num_tokens = T.unwrap();
    if (num_tokens == 0) return;

    const int64_t nb = NB.unwrap();
    RuntimeCheck(nvb >= 1 && nvb <= nb, "attn_res_fused_sm90: invalid nvb=", nvb, " for nb=", nb);
    if (write_prefix) {
      RuntimeCheck(nvb < nb, "attn_res_fused_sm90: write_prefix requires nvb < nb");
    }

    const bool has_add = prefix_b != nullptr;
    int64_t prefix_b_stride = 0;
    int64_t prefix_out_stride = 0;
    const bf16_t* prefix_b_ptr = nullptr;
    bf16_t* prefix_out_ptr = nullptr;
    if (has_add) {
      RuntimeCheck(prefix_out != nullptr, "attn_res_fused_sm90: prefix_out required when prefix_b is provided");
      TensorMatcher({T, kHidden}).with_dtype<bf16_t>().with_device(device_).with_strides({-1, 1}).verify(*prefix_b);
      TensorMatcher({T, kHidden}).with_dtype<bf16_t>().with_device(device_).with_strides({-1, 1}).verify(*prefix_out);
      prefix_b_ptr = static_cast<const bf16_t*>(prefix_b->data_ptr());
      prefix_out_ptr = static_cast<bf16_t*>(prefix_out->data_ptr());
      prefix_b_stride = prefix_b->stride(0);
      prefix_out_stride = prefix_out->stride(0);
      RuntimeCheck(reinterpret_cast<uintptr_t>(prefix_b_ptr) % 16 == 0, "prefix_b must be 16B aligned");
      RuntimeCheck(reinterpret_cast<uintptr_t>(prefix_out_ptr) % 16 == 0, "prefix_out must be 16B aligned");
      RuntimeCheck(
          prefix_b_stride % 8 == 0 && prefix_out_stride % 8 == 0, "prefix_b/out strides must be multiples of 8");
    }

    RuntimeCheck(reinterpret_cast<uintptr_t>(prefix_a.data_ptr()) % 16 == 0, "prefix_a must be 16B aligned");
    RuntimeCheck(reinterpret_cast<uintptr_t>(bank.data_ptr()) % 16 == 0, "bank must be 16B aligned");
    RuntimeCheck(reinterpret_cast<uintptr_t>(cw.data_ptr()) % 16 == 0, "cw must be 16B aligned");
    RuntimeCheck(reinterpret_cast<uintptr_t>(ow.data_ptr()) % 16 == 0, "ow must be 16B aligned");
    RuntimeCheck(reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0, "out must be 16B aligned");
    RuntimeCheck(
        prefix_a.stride(0) % 8 == 0 && bank.stride(0) % 8 == 0 && bank.stride(1) % 8 == 0 && out.stride(0) % 8 == 0,
        "attn_res_fused_sm90: row strides must be multiples of 8 bf16 elements");

    const DLDevice dev = device_.unwrap();
    const uint32_t sm_count = runtime::get_sm_count(dev.device_id);
    const uint32_t max_blocks = sm_count * 2u;
    const uint32_t grid =
        static_cast<uint32_t>(num_tokens < static_cast<int64_t>(max_blocks) ? num_tokens : max_blocks);
    const bool stream_bank = num_tokens >= 257;

    auto dispatch = [&](auto stream_tag, auto add_tag) {
      constexpr bool kStream = decltype(stream_tag)::value;
      constexpr bool kAdd = decltype(add_tag)::value;
      LaunchKernel(dim3(grid), dim3(kimi_k3::kAttnResSM90Threads), dev)
          .enable_pdl(kUsePDL)(
              kimi_k3::attn_res_fused_sm90_kernel<kHidden, kUsePDL, kStream, kAdd>,
              static_cast<const bf16_t*>(prefix_a.data_ptr()),
              prefix_b_ptr,
              prefix_out_ptr,
              static_cast<bf16_t*>(bank.data_ptr()),
              static_cast<const fp32_t*>(cw.data_ptr()),
              static_cast<const bf16_t*>(ow.data_ptr()),
              static_cast<bf16_t*>(out.data_ptr()),
              num_tokens,
              static_cast<int64_t>(prefix_a.stride(0)),
              prefix_b_stride,
              prefix_out_stride,
              static_cast<int64_t>(bank.stride(0)),
              static_cast<int64_t>(bank.stride(1)),
              static_cast<int64_t>(out.stride(0)),
              static_cast<int>(nvb),
              static_cast<float>(eps),
              write_prefix);
    };

    if (stream_bank) {
      if (has_add) {
        dispatch(std::true_type{}, std::true_type{});
      } else {
        dispatch(std::true_type{}, std::false_type{});
      }
    } else {
      if (has_add) {
        dispatch(std::false_type{}, std::true_type{});
      } else {
        dispatch(std::false_type{}, std::false_type{});
      }
    }
  }

  static void
  run(const tvm::ffi::TensorView prefix_sum,
      const tvm::ffi::TensorView bank,
      const tvm::ffi::TensorView cw,
      const tvm::ffi::TensorView ow,
      const tvm::ffi::TensorView out,
      int64_t nvb,
      double eps,
      bool write_prefix) {
    launch_impl(prefix_sum, nullptr, nullptr, bank, cw, ow, out, nvb, eps, write_prefix);
  }

  static void run_add(
      const tvm::ffi::TensorView prefix_a,
      const tvm::ffi::TensorView prefix_b,
      const tvm::ffi::TensorView prefix_out,
      const tvm::ffi::TensorView bank,
      const tvm::ffi::TensorView cw,
      const tvm::ffi::TensorView ow,
      const tvm::ffi::TensorView out,
      int64_t nvb,
      double eps,
      bool write_prefix) {
    launch_impl(prefix_a, &prefix_b, &prefix_out, bank, cw, ow, out, nvb, eps, write_prefix);
  }
};

}  // namespace sglang
