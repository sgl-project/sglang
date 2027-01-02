// Bit-exact Hy4-Flash (hc_mult=4, hidden_size=3072, bf16) iHC kernels for SM90 / SM100 / SM103:
//   1. hy4_ihc_cluster6_3072_kernel: 1-launch 6-CTA thread-block-cluster kernel for small T (1 wave of clusters),
//      replaying the exact BlockedLayout (sizePerThread=8 / 4) reduction trees and PTX rounding of
//      _hy4_ihc_post_stage1 / _hy4_ihc_pre_stage1 + _hy4_ihc_pre_stage2_norm in distributed shared memory (0-ULP).
//   2. hy4_ihc_stage2_3072_kernel: 256-thread Stage-2 combine + RMSNorm kernel for larger T (kNSplit in {12, 48, 96},
//      kPartStride = 16, 16B sizePerThread=8 loads), matching _hy4_ihc_pre_stage2_norm bit-for-bit (0-ULP).
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <sgl_kernel/ptx/barrier.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <algorithm>
#include <cstdint>

namespace sglang {

namespace device::hy4_ihc_exact {

SGL_DEVICE float div_approx(float a, float b) {
  float r;
  asm("div.approx.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

SGL_DEVICE float rsqrt_ftz(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

// Matches Triton's exact tl.sigmoid(x) PTX lowering: 1.0f / (1.0f + exp2f(x * -log2(e))).
SGL_DEVICE float sigmoid_triton_exact(float x) {
  float prod, ex, denom, res;
  asm("mul.rn.f32 %0, %4, 0fBFB8AA3B;\n\t"
      "ex2.approx.f32 %1, %0;\n\t"
      "add.rn.f32 %2, %1, 0f3F800000;\n\t"
      "div.full.f32 %3, 0f3F800000, %2;"
      : "=&f"(prod), "=&f"(ex), "=&f"(denom), "=f"(res)
      : "f"(x));
  return res;
}

SGL_DEVICE float2 add2_rn(float2 a, float2 b) {
  return make_float2(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y));
}

// Matches Triton's BLOCK_D=4096, num_warps=8 (sizePerThread=8 = 16B) per-thread square pair-tree.
template <typename V8>
SGL_DEVICE float2 sq_pair_tree_v8(const V8& v) {
  float2 p[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const auto fv = device::cast<fp32x2_t>(v[j]);
    p[j] = make_float2(__fmul_rn(fv.x, fv.x), __fmul_rn(fv.y, fv.y));
  }
  return add2_rn(add2_rn(p[0], p[1]), add2_rn(p[2], p[3]));
}

SGL_DEVICE float reduce_cta_3072_exact(float2 s03, float2 s47, uint32_t tid, float* s_ysum, float eps) {
  if (tid < 256) {
    const uint32_t warp_id = tid / 32;
    const uint32_t lane_id = tid % 32;
    const float2 s07 = add2_rn(s03, s47);
    float lsum = __fadd_rn(s07.x, s07.y);
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
      lsum = __fadd_rn(lsum, __shfl_xor_sync(0xffffffffu, lsum, off));
    }
    if (lane_id == 0) s_ysum[warp_id] = lsum;
  }
  __syncthreads();
  const float u0 = __fadd_rn(__fadd_rn(s_ysum[0], s_ysum[4]), __fadd_rn(s_ysum[2], s_ysum[6]));
  const float u1 = __fadd_rn(__fadd_rn(s_ysum[1], s_ysum[5]), __fadd_rn(s_ysum[3], s_ysum[7]));
  return rsqrt_ftz(__fadd_rn(__fmul_rn(div_approx(1.0f, 3072.0f), __fadd_rn(u0, u1)), eps));
}

SGL_DEVICE void st_async_v4(uint32_t remote_addr, float4 v, uint32_t remote_bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :
               : "r"(remote_addr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(remote_bar)
               : "memory");
}

SGL_DEVICE void mbar_wait_p0(uint64_t* bar) {
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "WAIT_%=: mbarrier.try_wait.parity.relaxed.cluster.shared::cta.b64 p, [%0], 0;\n\t"
      "@!p bra WAIT_%=;\n\t}\n"
      :
      : "r"(device::ptx::to_shared(bar))
      : "memory");
  asm volatile("fence.acquire.sync_restrict::shared::cluster.cluster;" ::: "memory");
}

}  // namespace device::hy4_ihc_exact

template <int kNSplit, int kPartStride, bool kUsePDL>
__global__ __launch_bounds__(256) void hy4_ihc_stage2_3072_kernel(
    const bf16_t* __restrict__ x_ptr,
    const float* __restrict__ part_ptr,
    const float* __restrict__ scale_ptr,
    const float* __restrict__ base_ptr,
    const bf16_t* __restrict__ w_ptr,
    bf16_t* __restrict__ y_ptr,
    float* __restrict__ post_ptr,
    float magnitude,
    float norm_eps,
    float hc_eps,
    float rms_eps) {
  using namespace device;
  using namespace device::hy4_ihc_exact;
  using T2 = packed_t<bf16_t>;
  using V8 = AlignedVector<T2, 4>;  // 8 bf16 = 16B per thread (matches Triton sizePerThread=8)

  const int64_t t = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const bool has_hi = tid < 128;

  __shared__ float s_pre[4];
  __shared__ float s_rsqrt;
  __shared__ float s_ysum[8];

  V8 w_lo, w_hi;
  w_lo.load(w_ptr, tid);
  if (has_hi) w_hi.load(w_ptr + 2048, tid);

  PDLWaitPrimary<kUsePDL>();

  const bf16_t* x_row = x_ptr + t * 12288;
  V8 x0_lo, x1_lo, x2_lo, x3_lo;
  V8 x0_hi, x1_hi, x2_hi, x3_hi;
  x0_lo.load(x_row, tid);
  x1_lo.load(x_row + 3072, tid);
  x2_lo.load(x_row + 6144, tid);
  x3_lo.load(x_row + 9216, tid);
  if (has_hi) {
    x0_hi.load(x_row + 2048, tid);
    x1_hi.load(x_row + 3072 + 2048, tid);
    x2_hi.load(x_row + 6144 + 2048, tid);
    x3_hi.load(x_row + 9216 + 2048, tid);
  }

  if (tid < 9) {
    const float* row = part_ptr + t * kNSplit * kPartStride;
    float acc = 0.0f;
    for (int s = 0; s < kNSplit; ++s) {
      acc = __fadd_rn(acc, row[s * kPartStride + tid]);
    }
    if (tid == 0) {
      s_rsqrt = rsqrt_ftz(__fadd_rn(__fmul_rn(div_approx(1.0f, 12288.0f), acc), norm_eps));
    }
    __syncwarp(0x1ff);
    if (tid >= 1 && tid <= 8) {
      const int idx = tid - 1;
      const float z = __fadd_rn(__fmul_rn(__fmul_rn(acc, s_rsqrt), scale_ptr[idx < 4 ? 0 : 1]), base_ptr[idx]);
      const float sig = sigmoid_triton_exact(z);
      if (idx < 4) {
        s_pre[idx] = __fadd_rn(sig, hc_eps);
      } else {
        post_ptr[t * 4 + (idx - 4)] = __fadd_rn(__fmul_rn(magnitude, sig), hc_eps);
      }
    }
  }
  __syncthreads();

  const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
  auto combine_v8 = [&](const V8& a0, const V8& a1, const V8& a2, const V8& a3) {
    V8 r;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const auto v0 = cast<fp32x2_t>(a0[j]);
      const auto v1 = cast<fp32x2_t>(a1[j]);
      const auto v2 = cast<fp32x2_t>(a2[j]);
      const auto v3 = cast<fp32x2_t>(a3[j]);
      const float c0 = __fadd_rn(
          __fadd_rn(__fadd_rn(__fmul_rn(p0, v0.x), __fmul_rn(p1, v1.x)), __fmul_rn(p2, v2.x)), __fmul_rn(p3, v3.x));
      const float c1 = __fadd_rn(
          __fadd_rn(__fadd_rn(__fmul_rn(p0, v0.y), __fmul_rn(p1, v1.y)), __fmul_rn(p2, v2.y)), __fmul_rn(p3, v3.y));
      r[j] = cast<T2>(fp32x2_t{c0, c1});
    }
    return r;
  };

  const V8 r_lo = combine_v8(x0_lo, x1_lo, x2_lo, x3_lo);
  V8 r_hi;
  const float2 s03 = sq_pair_tree_v8(r_lo);
  float2 s47 = make_float2(0.0f, 0.0f);
  if (has_hi) {
    r_hi = combine_v8(x0_hi, x1_hi, x2_hi, x3_hi);
    s47 = sq_pair_tree_v8(r_hi);
  }
  const float inv_y = reduce_cta_3072_exact(s03, s47, tid, s_ysum, rms_eps);

  auto scale_store = [&](const V8& r, const V8& w, bf16_t* dst) {
    V8 out_y;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const auto rv = cast<fp32x2_t>(r[j]);
      const auto wv = cast<fp32x2_t>(w[j]);
      out_y[j] = cast<T2>(fp32x2_t{__fmul_rn(__fmul_rn(inv_y, rv.x), wv.x), __fmul_rn(__fmul_rn(inv_y, rv.y), wv.y)});
    }
    out_y.store(dst, tid);
  };
  scale_store(r_lo, w_lo, y_ptr + t * 3072);
  if (has_hi) {
    scale_store(r_hi, w_hi, y_ptr + t * 3072 + 2048);
  }
  PDLTriggerSecondary<kUsePDL>();
}

template <bool kHasOut, bool kOutNorm, bool kUsePDL>
__global__ __cluster_dims__(6, 1, 1) __launch_bounds__(512) void hy4_ihc_cluster6_3072_kernel(
    const bf16_t* __restrict__ out_ptr,
    const bf16_t* __restrict__ res_ptr,
    const float* __restrict__ post_ptr,
    const bf16_t* __restrict__ out_w_ptr,
    const float* __restrict__ fn_ptr,
    const float* __restrict__ scale_ptr,
    const float* __restrict__ base_ptr,
    const bf16_t* __restrict__ rms_w_ptr,
    bf16_t* __restrict__ new_res_ptr,
    bf16_t* __restrict__ y_ptr,
    float* __restrict__ next_post_ptr,
    float out_eps,
    float norm_eps,
    float hc_eps,
    float rms_eps,
    float magnitude) {
  using namespace device;
  using namespace device::hy4_ihc_exact;
  using T2 = packed_t<bf16_t>;
  using V4 = AlignedVector<T2, 2>;
  using V8 = AlignedVector<T2, 4>;

  struct Smem {
    alignas(16) float local_wsum[4][4][12];
    alignas(16) float pool1[6][4][4][12];
    alignas(16) float2 local_ysq[64];
    alignas(16) float2 y_sq[6][64];
    alignas(16) bf16_t x_smem[4][512];
    float out_wsum[8];
    float s_inv_out;
    float s_pre[4];
    float s_rsqrt;
    uint64_t bar[2];
  };
  __shared__ Smem s;

  const uint32_t tid = threadIdx.x;
  const uint32_t rank = blockIdx.x;
  const int64_t t = blockIdx.y;
  const uint32_t m = tid / 128;
  const uint32_t tid_m = tid % 128;
  const uint32_t warp_m = tid_m / 32;
  const uint32_t lane = tid_m % 32;

  if (tid == 0) {
    device::ptx::mbar_init(&s.bar[0], 1);
    device::ptx::mbar_init(&s.bar[1], 1);
    device::ptx::mbar_arrive_expect_tx(&s.bar[0], 6 * 4 * 4 * 12 * sizeof(float));
    device::ptx::mbar_arrive_expect_tx(&s.bar[1], 6 * 64 * sizeof(float2));
    device::ptx::fence_barrier_init();
  }
  device::ptx::bar_cluster_arrive_relaxed();

  const int col_base = rank * 512;
  V4 w_out_v;
  if constexpr (kHasOut && kOutNorm) {
    w_out_v.load(out_w_ptr + col_base, tid_m);
  }
  V8 w_rms_v8;
  if (tid < 64) {
    w_rms_v8.load(rms_w_ptr + col_base, tid);
  }
  float4 fn_v[8];
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    fn_v[n] = __ldg(reinterpret_cast<const float4*>(fn_ptr + n * 12288 + m * 3072 + col_base) + tid_m);
  }

  PDLWaitPrimary<kUsePDL>();
  device::ptx::bar_cluster_wait_acquire();

  V4 res_v;
  res_v.load(res_ptr + t * 12288 + m * 3072 + col_base, tid_m);

  V4 out_v;
  float gate = 0.0f;
  if constexpr (kHasOut) {
    out_v.load(out_ptr + t * 3072 + col_base, tid_m);
    gate = post_ptr[t * 4 + m];
  }

  if constexpr (kHasOut && kOutNorm) {
    if (tid < 256) {
      V8 o_lo, o_hi;
      o_lo.load(out_ptr + t * 3072, tid);
      const float2 s03 = sq_pair_tree_v8(o_lo);
      float2 s47 = make_float2(0.0f, 0.0f);
      if (tid < 128) {
        o_hi.load(out_ptr + t * 3072 + 2048, tid);
        s47 = sq_pair_tree_v8(o_hi);
      }
      const float2 s07 = add2_rn(s03, s47);
      float lsum = __fadd_rn(s07.x, s07.y);
#pragma unroll
      for (int off = 16; off >= 1; off >>= 1) {
        lsum = __fadd_rn(lsum, __shfl_xor_sync(0xffffffffu, lsum, off));
      }
      if ((tid % 32) == 0) s.out_wsum[tid / 32] = lsum;
    }
    __syncthreads();
    if (tid == 0) {
      const float u0 = __fadd_rn(__fadd_rn(s.out_wsum[0], s.out_wsum[4]), __fadd_rn(s.out_wsum[2], s.out_wsum[6]));
      const float u1 = __fadd_rn(__fadd_rn(s.out_wsum[1], s.out_wsum[5]), __fadd_rn(s.out_wsum[3], s.out_wsum[7]));
      s.s_inv_out = rsqrt_ftz(__fadd_rn(__fmul_rn(div_approx(1.0f, 3072.0f), __fadd_rn(u0, u1)), out_eps));
    }
    __syncthreads();
  }

  float xf[4];
  if constexpr (kHasOut) {
    const float inv_o = s.s_inv_out;
    V4 nr_pack;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      auto op = cast<fp32x2_t>(out_v[j]);
      if constexpr (kOutNorm) {
        const auto wp = cast<fp32x2_t>(w_out_v[j]);
        op = cast<fp32x2_t>(
            cast<T2>(fp32x2_t{__fmul_rn(__fmul_rn(op.x, inv_o), wp.x), __fmul_rn(__fmul_rn(op.y, inv_o), wp.y)}));
      }
      const auto rp = cast<fp32x2_t>(res_v[j]);
      nr_pack[j] = cast<T2>(fp32x2_t{__fadd_rn(__fmul_rn(gate, op.x), rp.x), __fadd_rn(__fmul_rn(gate, op.y), rp.y)});
      const auto xp = cast<fp32x2_t>(nr_pack[j]);
      xf[2 * j] = xp.x;
      xf[2 * j + 1] = xp.y;
    }
    nr_pack.store(new_res_ptr + t * 12288 + m * 3072 + col_base, tid_m);
    nr_pack.store(&s.x_smem[m][0], tid_m);
  } else {
    res_v.store(&s.x_smem[m][0], tid_m);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const auto xp = cast<fp32x2_t>(res_v[j]);
      xf[2 * j] = xp.x;
      xf[2 * j + 1] = xp.y;
    }
  }

  auto warp_sum4 = [&](float e0, float e1, float e2, float e3, int slot) {
    float tsum = __fadd_rn(__fadd_rn(e0, e2), __fadd_rn(e1, e3));
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
      tsum = __fadd_rn(tsum, __shfl_xor_sync(0xffffffffu, tsum, off));
    }
    if (lane == 0) s.local_wsum[m][warp_m][slot] = tsum;
  };
  warp_sum4(__fmul_rn(xf[0], xf[0]), __fmul_rn(xf[1], xf[1]), __fmul_rn(xf[2], xf[2]), __fmul_rn(xf[3], xf[3]), 0);
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    warp_sum4(
        __fmul_rn(xf[0], fn_v[n].x),
        __fmul_rn(xf[1], fn_v[n].y),
        __fmul_rn(xf[2], fn_v[n].z),
        __fmul_rn(xf[3], fn_v[n].w),
        1 + n);
  }
  if (lane == 0) {
    s.local_wsum[m][warp_m][9] = 0.0f;
    s.local_wsum[m][warp_m][10] = 0.0f;
    s.local_wsum[m][warp_m][11] = 0.0f;
  }
  __syncthreads();

  if (tid < 288) {
    const int dst = tid % 6;
    const int q = tid / 6;
    const float4 val = reinterpret_cast<const float4*>(&s.local_wsum[0][0][0])[q];
    float4* remote_base = reinterpret_cast<float4*>(&s.pool1[rank][0][0][0]) + q;
    st_async_v4(device::ptx::mapa_shared(remote_base, dst), val, device::ptx::mapa_shared(&s.bar[0], dst));
  }
  mbar_wait_p0(&s.bar[0]);

  if (tid < 9) {
    float acc = 0.0f;
    for (int pid_s = 0; pid_s < 12; ++pid_s) {
      const int sm = pid_s / 3;
      const int sub = pid_s % 3;
      const int r_even = 2 * sub;
      const int r_odd = 2 * sub + 1;
      const float w0 = s.pool1[r_even][sm][0][tid], w1 = s.pool1[r_even][sm][1][tid], w2 = s.pool1[r_even][sm][2][tid],
                  w3 = s.pool1[r_even][sm][3][tid];
      const float w4 = s.pool1[r_odd][sm][0][tid], w5 = s.pool1[r_odd][sm][1][tid], w6 = s.pool1[r_odd][sm][2][tid],
                  w7 = s.pool1[r_odd][sm][3][tid];
      const float u0 = __fadd_rn(__fadd_rn(w0, w4), __fadd_rn(w2, w6));
      const float u1 = __fadd_rn(__fadd_rn(w1, w5), __fadd_rn(w3, w7));
      acc = __fadd_rn(acc, __fadd_rn(u0, u1));
    }
    if (tid == 0) {
      s.s_rsqrt = rsqrt_ftz(__fadd_rn(__fmul_rn(div_approx(1.0f, 12288.0f), acc), norm_eps));
    }
    __syncwarp(0x1ff);
    if (tid >= 1 && tid <= 8) {
      const int idx = tid - 1;
      const float z = __fadd_rn(__fmul_rn(__fmul_rn(acc, s.s_rsqrt), scale_ptr[idx < 4 ? 0 : 1]), base_ptr[idx]);
      const float sig = sigmoid_triton_exact(z);
      if (idx < 4) {
        s.s_pre[idx] = __fadd_rn(sig, hc_eps);
      } else if (rank == 0) {
        next_post_ptr[t * 4 + (idx - 4)] = __fadd_rn(__fmul_rn(magnitude, sig), hc_eps);
      }
    }
  }
  __syncthreads();

  V8 r_out8;
  if (tid < 64) {
    const float p0 = s.s_pre[0], p1 = s.s_pre[1], p2 = s.s_pre[2], p3 = s.s_pre[3];
    V8 x0, x1, x2, x3;
    x0.load(&s.x_smem[0][0], tid);
    x1.load(&s.x_smem[1][0], tid);
    x2.load(&s.x_smem[2][0], tid);
    x3.load(&s.x_smem[3][0], tid);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const auto v0 = cast<fp32x2_t>(x0[j]);
      const auto v1 = cast<fp32x2_t>(x1[j]);
      const auto v2 = cast<fp32x2_t>(x2[j]);
      const auto v3 = cast<fp32x2_t>(x3[j]);
      const float a0 = __fadd_rn(
          __fadd_rn(__fadd_rn(__fmul_rn(p0, v0.x), __fmul_rn(p1, v1.x)), __fmul_rn(p2, v2.x)), __fmul_rn(p3, v3.x));
      const float a1 = __fadd_rn(
          __fadd_rn(__fadd_rn(__fmul_rn(p0, v0.y), __fmul_rn(p1, v1.y)), __fmul_rn(p2, v2.y)), __fmul_rn(p3, v3.y));
      r_out8[j] = cast<T2>(fp32x2_t{a0, a1});
    }
    s.local_ysq[tid] = sq_pair_tree_v8(r_out8);
  }
  __syncthreads();

  // 64 float2 = 32 float4 per CTA; broadcast to all 6 CTAs (32 * 6 = 192 threads).
  if (tid < 192) {
    const int dst = tid % 6;
    const int q = tid / 6;
    const float4 val = reinterpret_cast<const float4*>(&s.local_ysq[0])[q];
    float4* remote_base = reinterpret_cast<float4*>(&s.y_sq[rank][0]) + q;
    st_async_v4(device::ptx::mapa_shared(remote_base, dst), val, device::ptx::mapa_shared(&s.bar[1], dst));
  }
  mbar_wait_p0(&s.bar[1]);

  const float2 s03 = (tid < 256) ? s.y_sq[tid / 64][tid % 64] : make_float2(0.0f, 0.0f);
  const float2 s47 = (tid < 128) ? s.y_sq[4 + tid / 64][tid % 64] : make_float2(0.0f, 0.0f);
  const float inv_y = reduce_cta_3072_exact(s03, s47, tid, s.out_wsum, rms_eps);
  if (tid < 64) {
    V8 out_y;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const auto rv = cast<fp32x2_t>(r_out8[j]);
      const auto wv = cast<fp32x2_t>(w_rms_v8[j]);
      out_y[j] = cast<T2>(fp32x2_t{__fmul_rn(__fmul_rn(inv_y, rv.x), wv.x), __fmul_rn(__fmul_rn(inv_y, rv.y), wv.y)});
    }
    out_y.store(y_ptr + t * 3072 + col_base, tid);
  }
  PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL>
struct Hy4IhcExact3072 {
  static constexpr int64_t kHC = 4;
  static constexpr int64_t kHidden = 3072;
  static constexpr int64_t kPartStride = 16;

  template <bool kHasOut, bool kOutNorm>
  static int64_t max_active_clusters() {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(6, 1024, 1);
    cfg.blockDim = dim3(512, 1, 1);
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim = {6, 1, 1};
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    int clusters = 0;
    CHECK_CUDA(
        cudaOccupancyMaxActiveClusters(&clusters, hy4_ihc_cluster6_3072_kernel<kHasOut, kOutNorm, kUsePDL>, &cfg));
    return clusters;
  }

  static int64_t max_clusters_min() {
    const int64_t a = max_active_clusters<false, false>();
    const int64_t c = max_active_clusters<true, true>();
    return std::min(a, c);
  }

  template <bool kHasOut, bool kOutNorm>
  static void run_cluster6(
      const tvm::ffi::Optional<tvm::ffi::TensorView> out,
      const tvm::ffi::TensorView res,
      const tvm::ffi::Optional<tvm::ffi::TensorView> post,
      const tvm::ffi::Optional<tvm::ffi::TensorView> out_w,
      const tvm::ffi::TensorView fn,
      const tvm::ffi::TensorView sc,
      const tvm::ffi::TensorView bs,
      const tvm::ffi::TensorView rms_w,
      const tvm::ffi::Optional<tvm::ffi::TensorView> new_res,
      const tvm::ffi::TensorView y,
      const tvm::ffi::TensorView next_post,
      float out_eps,
      float norm_eps,
      float hc_eps,
      float rms_eps,
      float mag) {
    static_assert(kHasOut || !kOutNorm, "kOutNorm requires kHasOut");
    using namespace host;
    auto T = SymbolicSize{"num_tokens"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLGPU>();

    TensorMatcher({T, kHC, kHidden})  //
        .with_dtype<bf16_t>()
        .with_device(dev)
        .ensure_alignment(8)
        .verify(res);
    TensorMatcher({2 * kHC, kHC * kHidden})  //
        .with_dtype<fp32_t>()
        .with_device(dev)
        .ensure_alignment(16)
        .verify(fn);
    TensorMatcher({2})  //
        .with_dtype<fp32_t>()
        .with_device(dev)
        .verify(sc);
    TensorMatcher({2 * kHC})  //
        .with_dtype<fp32_t>()
        .with_device(dev)
        .verify(bs);
    TensorMatcher({kHidden})  //
        .with_dtype<bf16_t>()
        .with_device(dev)
        .ensure_alignment(16)
        .verify(rms_w);
    TensorMatcher({T, kHidden})  //
        .with_dtype<bf16_t>()
        .with_device(dev)
        .ensure_alignment(16)
        .verify(y);
    TensorMatcher({T, kHC})  //
        .with_dtype<fp32_t>()
        .with_device(dev)
        .verify(next_post);

    CHECK_HOST(out.has_value() == kHasOut && post.has_value() == kHasOut && new_res.has_value() == kHasOut);
    CHECK_HOST(out_w.has_value() == kOutNorm);

    if constexpr (kHasOut) {
      TensorMatcher({T, kHidden})  //
          .with_dtype<bf16_t>()
          .with_device(dev)
          .ensure_alignment(kOutNorm ? 16 : 8)
          .verify(out.value());
      TensorMatcher({T, kHC})  //
          .with_dtype<fp32_t>()
          .with_device(dev)
          .verify(post.value());
      TensorMatcher({T, kHC, kHidden})  //
          .with_dtype<bf16_t>()
          .with_device(dev)
          .ensure_alignment(8)
          .verify(new_res.value());
    }
    if constexpr (kOutNorm) {
      TensorMatcher({kHidden})  //
          .with_dtype<bf16_t>()
          .with_device(dev)
          .ensure_alignment(8)
          .verify(out_w.value());
    }

    const auto num_tokens = T.unwrap();
    if (num_tokens == 0) return;

    LaunchKernel(dim3(6, static_cast<uint32_t>(num_tokens)), 512, dev.unwrap())
        .config({.use_pdl = kUsePDL, .cluster_dim = dim3(6, 1, 1)})(
            hy4_ihc_cluster6_3072_kernel<kHasOut, kOutNorm, kUsePDL>,
            kHasOut ? static_cast<const bf16_t*>(out.value().data_ptr()) : nullptr,
            static_cast<const bf16_t*>(res.data_ptr()),
            kHasOut ? static_cast<const float*>(post.value().data_ptr()) : nullptr,
            kOutNorm ? static_cast<const bf16_t*>(out_w.value().data_ptr()) : nullptr,
            static_cast<const float*>(fn.data_ptr()),
            static_cast<const float*>(sc.data_ptr()),
            static_cast<const float*>(bs.data_ptr()),
            static_cast<const bf16_t*>(rms_w.data_ptr()),
            kHasOut ? static_cast<bf16_t*>(new_res.value().data_ptr()) : nullptr,
            static_cast<bf16_t*>(y.data_ptr()),
            static_cast<float*>(next_post.data_ptr()),
            out_eps,
            norm_eps,
            hc_eps,
            rms_eps,
            mag);
  }

  static void run_stage2(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView part,
      const tvm::ffi::TensorView sc,
      const tvm::ffi::TensorView bs,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView y,
      const tvm::ffi::TensorView post,
      float mag,
      float neps,
      float hc_eps,
      float reps) {
    using namespace host;
    auto N = SymbolicSize{"num_tokens"};
    auto NSplit = SymbolicSize{"nsplit"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLGPU>();

    TensorMatcher({N, kHC, kHidden}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(16).verify(x);
    TensorMatcher({N, NSplit, kPartStride}).with_dtype<fp32_t>().with_device(dev).verify(part);
    TensorMatcher({2}).with_dtype<fp32_t>().with_device(dev).verify(sc);
    TensorMatcher({2 * kHC}).with_dtype<fp32_t>().with_device(dev).verify(bs);
    TensorMatcher({kHidden}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(16).verify(w);
    TensorMatcher({N, kHidden}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(16).verify(y);
    TensorMatcher({N, kHC}).with_dtype<fp32_t>().with_device(dev).verify(post);

    const auto nsplit = NSplit.unwrap();
    CHECK_HOST(nsplit == 12 || nsplit == 48 || nsplit == 96) << nsplit;

    const auto num_tokens = N.unwrap();
    if (num_tokens == 0) return;

    auto launch = [&](auto kernel) {
      LaunchKernel(static_cast<uint32_t>(num_tokens), 256, dev.unwrap())
          .enable_pdl(kUsePDL)(
              kernel,
              static_cast<const bf16_t*>(x.data_ptr()),
              static_cast<const float*>(part.data_ptr()),
              static_cast<const float*>(sc.data_ptr()),
              static_cast<const float*>(bs.data_ptr()),
              static_cast<const bf16_t*>(w.data_ptr()),
              static_cast<bf16_t*>(y.data_ptr()),
              static_cast<float*>(post.data_ptr()),
              mag,
              neps,
              hc_eps,
              reps);
    };
    if (nsplit == 12) {
      launch(hy4_ihc_stage2_3072_kernel<12, kPartStride, kUsePDL>);
    } else if (nsplit == 48) {
      launch(hy4_ihc_stage2_3072_kernel<48, kPartStride, kUsePDL>);
    } else {
      launch(hy4_ihc_stage2_3072_kernel<96, kPartStride, kUsePDL>);
    }
  }
};

}  // namespace sglang
