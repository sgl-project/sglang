// SPDX-License-Identifier: Apache-2.0

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <cmath>
#include <cstdint>
#include <limits>

#if !defined(USE_ROCM) && defined(SGL_CUDA_ARCH) && (SGL_CUDA_ARCH != 900)
#error "norm_ctrl_sm90.cuh requires SM90 (Hopper compute capability 9.0)"
#endif

namespace sglang::inkling2_norm_ctrl_sm90 {

namespace {

constexpr int32_t kD = 2304;
constexpr float kInvD = 1.0f / static_cast<float>(kD);
constexpr int32_t kRank = 64;

// 288 threads = 9 warps; 288 * 8 = 2304 exact, so every thread issues coalesced
// 128-bit (uint4 / 2x float4) loads and stores with zero scalar tail.
constexpr int32_t kNormBlock = 288;
constexpr int32_t kNormWarps = 9;
constexpr int32_t kNormElems = 8;

// 256 threads = 8 warps for mma.m16n8k16 controller GEMMs.
constexpr int32_t kGemmBlock = 256;

struct Ptr4 {
  bf16_t const* p[4];
};

struct alignas(32) u32x8 {
  uint32_t v[8];
};

SGL_DEVICE float rsqrt_approx_f32(float x) {
  float y;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

SGL_DEVICE float tanh_approx_f32(float x) {
  float y;
  asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

SGL_DEVICE uint4 ld_bf16x8(bf16_t const* ptr) {
  return *reinterpret_cast<uint4 const*>(ptr);
}

SGL_DEVICE uint4 ldg_bf16x8(bf16_t const* ptr) {
  return __ldg(reinterpret_cast<uint4 const*>(ptr));
}

SGL_DEVICE void st_bf16x8(bf16_t* ptr, uint4 v) {
  *reinterpret_cast<uint4*>(ptr) = v;
}

SGL_DEVICE void unpack_bf16x8(uint4 u, float (&f)[kNormElems]) {
  bf16x2_t p0, p1, p2, p3;
  p0 = *reinterpret_cast<bf16x2_t const*>(&u.x);
  p1 = *reinterpret_cast<bf16x2_t const*>(&u.y);
  p2 = *reinterpret_cast<bf16x2_t const*>(&u.z);
  p3 = *reinterpret_cast<bf16x2_t const*>(&u.w);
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

SGL_DEVICE uint4 pack_bf16x8(float const (&f)[kNormElems]) {
  bf16x2_t const p0 = __floats2bfloat162_rn(f[0], f[1]);
  bf16x2_t const p1 = __floats2bfloat162_rn(f[2], f[3]);
  bf16x2_t const p2 = __floats2bfloat162_rn(f[4], f[5]);
  bf16x2_t const p3 = __floats2bfloat162_rn(f[6], f[7]);
  uint4 u;
  u.x = *reinterpret_cast<uint32_t const*>(&p0);
  u.y = *reinterpret_cast<uint32_t const*>(&p1);
  u.z = *reinterpret_cast<uint32_t const*>(&p2);
  u.w = *reinterpret_cast<uint32_t const*>(&p3);
  return u;
}

SGL_DEVICE void ldg_f32x8(float const* ptr, float (&f)[kNormElems]) {
  float4 const* p4 = reinterpret_cast<float4 const*>(ptr);
  float4 const a = __ldg(p4);
  float4 const b = __ldg(p4 + 1);
  f[0] = a.x;
  f[1] = a.y;
  f[2] = a.z;
  f[3] = a.w;
  f[4] = b.x;
  f[5] = b.y;
  f[6] = b.z;
  f[7] = b.w;
}

SGL_DEVICE void ld_f32x8(float const* ptr, float (&f)[kNormElems]) {
  float4 const* p4 = reinterpret_cast<float4 const*>(ptr);
  float4 const a = p4[0];
  float4 const b = p4[1];
  f[0] = a.x;
  f[1] = a.y;
  f[2] = a.z;
  f[3] = a.w;
  f[4] = b.x;
  f[5] = b.y;
  f[6] = b.z;
  f[7] = b.w;
}

SGL_DEVICE void ldcs_f32x8(float const* ptr, float (&f)[kNormElems]) {
  float4 const* p4 = reinterpret_cast<float4 const*>(ptr);
  float4 const a = __ldcs(p4);
  float4 const b = __ldcs(p4 + 1);
  f[0] = a.x;
  f[1] = a.y;
  f[2] = a.z;
  f[3] = a.w;
  f[4] = b.x;
  f[5] = b.y;
  f[6] = b.z;
  f[7] = b.w;
}

SGL_DEVICE float
compute_rstd_block9(float const (&x)[kNormElems], float eps, int32_t warp, int32_t lane, float s_red[kNormWarps]) {
  float sq = 0.0f;
#pragma unroll
  for (int32_t i = 0; i < kNormElems; ++i) {
    sq = __fadd_rn(sq, __fmul_rn(x[i], x[i]));
  }
  sq = device::warp::reduce_sum(sq);
  if (lane == 0) s_red[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    float const v = device::warp::reduce_sum((lane < kNormWarps) ? s_red[lane] : 0.0f);
    if (lane == 0) {
      s_red[0] = rsqrt_approx_f32(__fadd_rn(__fdiv_rn(v, static_cast<float>(kD)), eps));
    }
  }
  __syncthreads();
  float const rstd = s_red[0];
  __syncthreads();
  return rstd;
}

SGL_DEVICE u32x8 ld_w_v8(void const* ptr) {
  u32x8 r{};
#if defined(__CUDA_ARCH__)
  auto const* p = static_cast<uint8_t const*>(ptr);
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3])
               : "l"(p));
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
               : "l"(p + 16));
#endif
  return r;
}

SGL_DEVICE u32x8 ld_x_v8(void const* ptr) {
  u32x8 r{};
#if defined(__CUDA_ARCH__)
  auto const* p = static_cast<uint8_t const*>(ptr);
  asm volatile("ld.global.ca.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3])
               : "l"(p));
  asm volatile("ld.global.ca.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(r.v[4]), "=r"(r.v[5]), "=r"(r.v[6]), "=r"(r.v[7])
               : "l"(p + 16));
#endif
  return r;
}

// Four mma.m16n8k16 steps over a K=64 slice with an identical K-permutation on
// both A and W (16*t + 4*i + j is a bijection on [0, 64)).
SGL_DEVICE void mma_v8(float (&acc)[4], u32x8 const& x0, u32x8 const& x1, u32x8 const& w) {
#if defined(__CUDA_ARCH__)
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(x0.v[2 * i]),
          "r"(x1.v[2 * i]),
          "r"(x0.v[2 * i + 1]),
          "r"(x1.v[2 * i + 1]),
          "r"(w.v[2 * i]),
          "r"(w.v[2 * i + 1]));
  }
#endif
}

inline int32_t verify_stack_blocks(
    tvm::ffi::Optional<tvm::ffi::TensorView> const* blocks,
    int32_t max_blocks,
    host::SymbolicSize& T,
    host::SymbolicDevice& device,
    Ptr4& out_ptrs) {
  int32_t n_stack = 0;
  bool seen_none = false;
  for (int32_t i = 0; i < max_blocks; ++i) {
    if (blocks[i].has_value()) {
      CHECK_HOST(!seen_none) << "stack blocks must be packed in slots 0..n_stack-1";
      host::TensorMatcher({T, kD})  //
          .with_dtype<bf16_t>()
          .with_device(device)
          .ensure_alignment(16)
          .verify(blocks[i].value());
      out_ptrs.p[n_stack++] = static_cast<bf16_t const*>(blocks[i].value().data_ptr());
    } else {
      seen_none = true;
    }
  }
  for (int32_t i = n_stack; i < 4; ++i)
    out_ptrs.p[i] = nullptr;
  return n_stack;
}

}  // namespace

// Single-pass Block AttnRes (normalize_values=True) + RMSNorm -> BF16.
// Handles both N_Q=1 and N_Q=3 in a single CTA per token so residual blocks
// are read once across all queries.
template <bool HAS_ADDEND, int32_t N_STACK, int32_t N_Q>
__global__ void __launch_bounds__(kNormBlock, N_Q == 1 ? 4 : 3) attn_res_norm_sm90_kernel(
    Ptr4 stack_ptrs,
    bf16_t const* __restrict__ partial,
    bf16_t const* __restrict__ addend,
    float const* __restrict__ queries,
    bf16_t const* __restrict__ norm_w,
    bf16_t* __restrict__ out_normed,
    int64_t out_q_stride,
    int32_t T,
    float eps,
    float norm_eps) {
  constexpr int32_t N_SRC = N_STACK + 1;
  int32_t const t = static_cast<int32_t>(blockIdx.x);
  if (t >= T) return;
  int32_t const tid = static_cast<int32_t>(threadIdx.x);
  int32_t const lane = static_cast<int32_t>(device::get_lane_id());
  int32_t const warp = tid >> 5;
  int32_t const d0 = tid * kNormElems;
  int64_t const row_off = static_cast<int64_t>(t) * kD;

  // Prefetch static query weight(s) before waiting on the upstream kernel.
  float qv[N_Q][kNormElems];
#pragma unroll
  for (int32_t q = 0; q < N_Q; ++q) {
    ldg_f32x8(queries + static_cast<int64_t>(q) * kD + d0, qv[q]);
  }

  device::PDLWaitPrimary<true>();

  uint4 s_raw[N_STACK > 0 ? N_STACK : 1];
  uint4 p_raw{};
  float last_x[kNormElems];

  float sum_sq[N_SRC];
  float dots[N_Q][N_SRC];

  if constexpr (N_STACK > 0) {
#pragma unroll
    for (int32_t n = 0; n < N_STACK; ++n) {
      s_raw[n] = ld_bf16x8(stack_ptrs.p[n] + row_off + d0);
      float x[kNormElems];
      unpack_bf16x8(s_raw[n], x);
      float sq = 0.0f;
#pragma unroll
      for (int32_t q = 0; q < N_Q; ++q)
        dots[q][n] = 0.0f;
#pragma unroll
      for (int32_t i = 0; i < kNormElems; ++i) {
        sq += x[i] * x[i];
#pragma unroll
        for (int32_t q = 0; q < N_Q; ++q)
          dots[q][n] += qv[q][i] * x[i];
      }
      sum_sq[n] = sq;
    }
  }
  {
    p_raw = ld_bf16x8(partial + row_off + d0);
    unpack_bf16x8(p_raw, last_x);
    if constexpr (HAS_ADDEND) {
      uint4 const a_raw = ld_bf16x8(addend + row_off + d0);
      float ax[kNormElems];
      unpack_bf16x8(a_raw, ax);
#pragma unroll
      for (int32_t i = 0; i < kNormElems; ++i)
        last_x[i] = __fadd_rn(last_x[i], ax[i]);
    }
    float sq = 0.0f;
#pragma unroll
    for (int32_t q = 0; q < N_Q; ++q)
      dots[q][N_STACK] = 0.0f;
#pragma unroll
    for (int32_t i = 0; i < kNormElems; ++i) {
      sq += last_x[i] * last_x[i];
#pragma unroll
      for (int32_t q = 0; q < N_Q; ++q)
        dots[q][N_STACK] += qv[q][i] * last_x[i];
    }
    sum_sq[N_STACK] = sq;
  }

  __shared__ float s_red[kNormWarps][N_SRC * (1 + N_Q)];
  __shared__ float s_w[N_Q][N_SRC];

#pragma unroll
  for (int32_t n = 0; n < N_SRC; ++n) {
    float const vs = device::warp::reduce_sum(sum_sq[n]);
    if (lane == 0) s_red[warp][n] = vs;
#pragma unroll
    for (int32_t q = 0; q < N_Q; ++q) {
      float const vd = device::warp::reduce_sum(dots[q][n]);
      if (lane == 0) s_red[warp][(1 + q) * N_SRC + n] = vd;
    }
  }
  __syncthreads();

  if (warp == 0) {
    float inv_rms[N_SRC];
#pragma unroll
    for (int32_t n = 0; n < N_SRC; ++n) {
      float const vs = device::warp::reduce_sum((lane < kNormWarps) ? s_red[lane][n] : 0.0f);
      inv_rms[n] = rsqrt_approx_f32(__fadd_rn(__fmul_rn(vs, kInvD), eps));
    }
#pragma unroll
    for (int32_t q = 0; q < N_Q; ++q) {
      float logits[N_SRC];
#pragma unroll
      for (int32_t n = 0; n < N_SRC; ++n) {
        float const vd = device::warp::reduce_sum((lane < kNormWarps) ? s_red[lane][(1 + q) * N_SRC + n] : 0.0f);
        logits[n] = vd * inv_rms[n];
      }
      if (lane == 0) {
        float max_l = logits[0];
#pragma unroll
        for (int32_t n = 1; n < N_SRC; ++n)
          max_l = fmaxf(max_l, logits[n]);
        float exps[N_SRC];
        float sum_e = 0.0f;
#pragma unroll
        for (int32_t n = 0; n < N_SRC; ++n) {
          exps[n] = expf(logits[n] - max_l);
          sum_e += exps[n];
        }
        float const inv_sum = 1.0f / sum_e;
#pragma unroll
        for (int32_t n = 0; n < N_SRC; ++n) {
          s_w[q][n] = exps[n] * inv_rms[n] * inv_sum;
        }
      }
    }
  }
  __syncthreads();

  __shared__ float s_r9[kNormWarps];
#pragma unroll
  for (int32_t q = 0; q < N_Q; ++q) {
    float mix[kNormElems];
    float const wl = s_w[q][N_STACK];
    if constexpr (HAS_ADDEND) {
#pragma unroll
      for (int32_t i = 0; i < kNormElems; ++i)
        mix[i] = wl * last_x[i];
    } else {
      float px[kNormElems];
      unpack_bf16x8(p_raw, px);
#pragma unroll
      for (int32_t i = 0; i < kNormElems; ++i)
        mix[i] = wl * px[i];
    }
    if constexpr (N_STACK > 0) {
#pragma unroll
      for (int32_t n = 0; n < N_STACK; ++n) {
        float const wn = s_w[q][n];
        float sx[kNormElems];
        unpack_bf16x8(s_raw[n], sx);
#pragma unroll
        for (int32_t i = 0; i < kNormElems; ++i)
          mix[i] += wn * sx[i];
      }
    }
    float const rstd = compute_rstd_block9(mix, norm_eps, warp, lane, s_r9);
    float nw[kNormElems];
    unpack_bf16x8(ldg_bf16x8(norm_w + static_cast<int64_t>(q) * kD + d0), nw);
    if (q == N_Q - 1) {
      device::PDLTriggerSecondary<true>();
    }
    float out_f[kNormElems];
#pragma unroll
    for (int32_t i = 0; i < kNormElems; ++i) {
      out_f[i] = mix[i] * rstd * nw[i];
    }
    st_bf16x8(out_normed + static_cast<int64_t>(q) * out_q_stride + row_off + d0, pack_bf16x8(out_f));
  }
}

// Stage 1 of looped pre-attention:
//   blockIdx.y == 0: AttnRes dest weights -> dest_w [Q, T, N_SRC], pre-normed dest -> out_a
//   blockIdx.y == 1: Cross-pass msg weights -> msg_w [4, T, 2], pre-normed msgs 0..2 -> out_b
// When WRITE_CAT is true, out_a/out_b point into cat_3x [3, T, 4608] (dest in [0..2303],
// msg in [2304..4607], broadcasting dest 3x if IS_LOCAL).
// When WRITE_CAT is false (decode T <= 64), out_a is norm_dest [Q, T, 2304] and out_b is
// norm_msg [3, T, 2304], avoiding redundant 3x broadcast for SWA layers.
template <int32_t N_STACK, bool IS_LOCAL, bool WRITE_CAT>
__global__ void __launch_bounds__(kNormBlock, IS_LOCAL ? 4 : 3) loop_pre_attn_s1_sm90_kernel(
    Ptr4 stack_ptrs,
    bf16_t const* __restrict__ partial,
    float const* __restrict__ attn_q,
    bf16_t const* __restrict__ prev0,
    bf16_t const* __restrict__ prev1,
    float const* __restrict__ cross_q,
    float* __restrict__ dest_w,
    float* __restrict__ msg_w,
    bf16_t* __restrict__ out_a,
    bf16_t* __restrict__ out_b,
    int32_t T,
    float eps) {
  constexpr int32_t N_SRC = N_STACK + 1;
  constexpr int32_t Q_STREAMS = IS_LOCAL ? 1 : 3;
  int32_t const t = static_cast<int32_t>(blockIdx.x);
  int32_t const by = static_cast<int32_t>(blockIdx.y);
  if (t >= T) return;
  int32_t const tid = static_cast<int32_t>(threadIdx.x);
  int32_t const lane = static_cast<int32_t>(device::get_lane_id());
  int32_t const warp = tid >> 5;
  int32_t const d0 = tid * kNormElems;
  int64_t const row_off = static_cast<int64_t>(t) * kD;
  int64_t const T64 = static_cast<int64_t>(T);

  if (by == 0) {
    float qv[Q_STREAMS][kNormElems];
#pragma unroll
    for (int32_t q = 0; q < Q_STREAMS; ++q) {
      ldg_f32x8(attn_q + static_cast<int64_t>(q) * kD + d0, qv[q]);
    }
    device::PDLWaitPrimary<true>();

    uint4 s_raw[N_STACK];
    float sum_sq[N_SRC];
    float dots[Q_STREAMS][N_SRC];
#pragma unroll
    for (int32_t n = 0; n < N_STACK; ++n) {
      s_raw[n] = ld_bf16x8(stack_ptrs.p[n] + row_off + d0);
      float x[kNormElems];
      unpack_bf16x8(s_raw[n], x);
      float sq = 0.0f;
#pragma unroll
      for (int32_t q = 0; q < Q_STREAMS; ++q)
        dots[q][n] = 0.0f;
#pragma unroll
      for (int32_t i = 0; i < kNormElems; ++i) {
        sq += x[i] * x[i];
#pragma unroll
        for (int32_t q = 0; q < Q_STREAMS; ++q)
          dots[q][n] += qv[q][i] * x[i];
      }
      sum_sq[n] = sq;
    }
    uint4 const p_raw = ld_bf16x8(partial + row_off + d0);
    {
      float px[kNormElems];
      unpack_bf16x8(p_raw, px);
      float sq = 0.0f;
#pragma unroll
      for (int32_t q = 0; q < Q_STREAMS; ++q)
        dots[q][N_STACK] = 0.0f;
#pragma unroll
      for (int32_t i = 0; i < kNormElems; ++i) {
        sq += px[i] * px[i];
#pragma unroll
        for (int32_t q = 0; q < Q_STREAMS; ++q)
          dots[q][N_STACK] += qv[q][i] * px[i];
      }
      sum_sq[N_STACK] = sq;
    }

    __shared__ float s_red[kNormWarps][N_SRC * (1 + Q_STREAMS)];
    __shared__ float s_w[Q_STREAMS][N_SRC];
#pragma unroll
    for (int32_t n = 0; n < N_SRC; ++n) {
      float const vs = device::warp::reduce_sum(sum_sq[n]);
      if (lane == 0) s_red[warp][n] = vs;
#pragma unroll
      for (int32_t q = 0; q < Q_STREAMS; ++q) {
        float const vd = device::warp::reduce_sum(dots[q][n]);
        if (lane == 0) s_red[warp][(1 + q) * N_SRC + n] = vd;
      }
    }
    __syncthreads();

    if (warp == 0) {
      float inv_rms[N_SRC];
#pragma unroll
      for (int32_t n = 0; n < N_SRC; ++n) {
        float const vs = device::warp::reduce_sum((lane < kNormWarps) ? s_red[lane][n] : 0.0f);
        inv_rms[n] = rsqrt_approx_f32(__fadd_rn(__fmul_rn(vs, kInvD), eps));
      }
#pragma unroll
      for (int32_t q = 0; q < Q_STREAMS; ++q) {
        float logits[N_SRC];
#pragma unroll
        for (int32_t n = 0; n < N_SRC; ++n) {
          float const vd = device::warp::reduce_sum((lane < kNormWarps) ? s_red[lane][(1 + q) * N_SRC + n] : 0.0f);
          logits[n] = vd * inv_rms[n];
        }
        if (lane == 0) {
          float max_l = logits[0];
#pragma unroll
          for (int32_t n = 1; n < N_SRC; ++n)
            max_l = fmaxf(max_l, logits[n]);
          float exps[N_SRC];
          float sum_e = 0.0f;
#pragma unroll
          for (int32_t n = 0; n < N_SRC; ++n) {
            exps[n] = expf(logits[n] - max_l);
            sum_e += exps[n];
          }
          float const inv_sum = 1.0f / sum_e;
          float* dw = dest_w + (static_cast<int64_t>(q) * T64 + t) * N_SRC;
#pragma unroll
          for (int32_t n = 0; n < N_SRC; ++n) {
            float const wn = exps[n] * inv_rms[n] * inv_sum;
            s_w[q][n] = wn;
            dw[n] = wn;
          }
        }
      }
    }
    __syncthreads();

    __shared__ float s_r9[kNormWarps];
#pragma unroll
    for (int32_t q = 0; q < Q_STREAMS; ++q) {
      float mix[kNormElems];
      float const wl = s_w[q][N_STACK];
      {
        float px[kNormElems];
        unpack_bf16x8(p_raw, px);
#pragma unroll
        for (int32_t i = 0; i < kNormElems; ++i)
          mix[i] = wl * px[i];
      }
#pragma unroll
      for (int32_t n = 0; n < N_STACK; ++n) {
        float const wn = s_w[q][n];
        float sx[kNormElems];
        unpack_bf16x8(s_raw[n], sx);
#pragma unroll
        for (int32_t i = 0; i < kNormElems; ++i)
          mix[i] += wn * sx[i];
      }
      float const rstd = compute_rstd_block9(mix, eps, warp, lane, s_r9);
      if (q == Q_STREAMS - 1) {
        device::PDLTriggerSecondary<true>();
      }
      float out_f[kNormElems];
#pragma unroll
      for (int32_t i = 0; i < kNormElems; ++i)
        out_f[i] = __fmul_rn(mix[i], rstd);
      uint4 const packed = pack_bf16x8(out_f);
      if constexpr (WRITE_CAT) {
        int64_t const stream_stride = T64 * (2 * kD);
        int64_t const row_cat = static_cast<int64_t>(t) * (2 * kD) + d0;
        if constexpr (IS_LOCAL) {
          st_bf16x8(out_a + row_cat, packed);
          st_bf16x8(out_a + stream_stride + row_cat, packed);
          st_bf16x8(out_a + 2 * stream_stride + row_cat, packed);
        } else {
          st_bf16x8(out_a + static_cast<int64_t>(q) * stream_stride + row_cat, packed);
        }
      } else {
        st_bf16x8(out_a + (static_cast<int64_t>(q) * T64 + t) * kD + d0, packed);
      }
    }
    return;
  }

  // by == 1: cross-pass message bank (prev0, prev1) across all 4 queries (attn, k, v, mlp).
  device::PDLWaitPrimary<true>();
  float p0[kNormElems];
  float p1[kNormElems];
  unpack_bf16x8(ld_bf16x8(prev0 + row_off + d0), p0);
  unpack_bf16x8(ld_bf16x8(prev1 + row_off + d0), p1);

  float sq0 = 0.0f;
  float sq1 = 0.0f;
#pragma unroll
  for (int32_t i = 0; i < kNormElems; ++i) {
    sq0 += p0[i] * p0[i];
    sq1 += p1[i] * p1[i];
  }
  float d_p0[4];
  float d_p1[4];
#pragma unroll
  for (int32_t j = 0; j < 4; ++j) {
    float qj[kNormElems];
    ldg_f32x8(cross_q + static_cast<int64_t>(j) * kD + d0, qj);
    float a = 0.0f;
    float b = 0.0f;
#pragma unroll
    for (int32_t i = 0; i < kNormElems; ++i) {
      a += qj[i] * p0[i];
      b += qj[i] * p1[i];
    }
    d_p0[j] = a;
    d_p1[j] = b;
  }

  __shared__ float s_red10[kNormWarps][10];
  __shared__ float s_mw[3][2];
  sq0 = device::warp::reduce_sum(sq0);
  sq1 = device::warp::reduce_sum(sq1);
  if (lane == 0) {
    s_red10[warp][0] = sq0;
    s_red10[warp][1] = sq1;
  }
#pragma unroll
  for (int32_t j = 0; j < 4; ++j) {
    float const va = device::warp::reduce_sum(d_p0[j]);
    float const vb = device::warp::reduce_sum(d_p1[j]);
    if (lane == 0) {
      s_red10[warp][2 + j] = va;
      s_red10[warp][6 + j] = vb;
    }
  }
  __syncthreads();

  if (warp == 0) {
    float const v0 = device::warp::reduce_sum((lane < kNormWarps) ? s_red10[lane][0] : 0.0f);
    float const v1 = device::warp::reduce_sum((lane < kNormWarps) ? s_red10[lane][1] : 0.0f);
    float const inv0 = rsqrt_approx_f32(__fadd_rn(__fmul_rn(v0, kInvD), eps));
    float const inv1 = rsqrt_approx_f32(__fadd_rn(__fmul_rn(v1, kInvD), eps));
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      float const l0 = device::warp::reduce_sum((lane < kNormWarps) ? s_red10[lane][2 + j] : 0.0f) * inv0;
      float const l1 = device::warp::reduce_sum((lane < kNormWarps) ? s_red10[lane][6 + j] : 0.0f) * inv1;
      if (lane == 0) {
        float const ml = fmaxf(l0, l1);
        float const e0 = expf(l0 - ml);
        float const e1 = expf(l1 - ml);
        float const inv_s = 1.0f / (e0 + e1);
        float const w0 = e0 * inv0 * inv_s;
        float const w1 = e1 * inv1 * inv_s;
        float* mw_dst = msg_w + (static_cast<int64_t>(j) * T64 + t) * 2;
        mw_dst[0] = w0;
        mw_dst[1] = w1;
        if (j < 3) {
          s_mw[j][0] = w0;
          s_mw[j][1] = w1;
        }
      }
    }
  }
  __syncthreads();

  __shared__ float s_r9[kNormWarps];
#pragma unroll
  for (int32_t j = 0; j < 3; ++j) {
    float const w0 = s_mw[j][0];
    float const w1 = s_mw[j][1];
    float m[kNormElems];
#pragma unroll
    for (int32_t i = 0; i < kNormElems; ++i) {
      m[i] = w0 * p0[i] + w1 * p1[i];
    }
    float const rstd = compute_rstd_block9(m, eps, warp, lane, s_r9);
    if (j == 2) {
      device::PDLTriggerSecondary<true>();
    }
    float out_f[kNormElems];
#pragma unroll
    for (int32_t i = 0; i < kNormElems; ++i)
      out_f[i] = __fmul_rn(m[i], rstd);
    uint4 const packed = pack_bf16x8(out_f);
    if constexpr (WRITE_CAT) {
      int64_t const off = (static_cast<int64_t>(j) * T64 + t) * (2 * kD) + kD + d0;
      st_bf16x8(out_b + off, packed);
    } else {
      st_bf16x8(out_b + (static_cast<int64_t>(j) * T64 + t) * kD + d0, packed);
    }
  }
}

// Stage 1 of looped pre-MLP:
//   blockIdx.y == 0: AttnRes dest weights -> dest_w [T, N_SRC], pre-normed dest -> cat_1x[:, 0..2303]
//   blockIdx.y == 1: Reconstruct mlp_msg from (prev0, prev1, mlp_msg_w) and pre-norm -> cat_1x[:, 2304..4607]
template <bool HAS_ADDEND, int32_t N_STACK>
__global__ void __launch_bounds__(kNormBlock, 4) loop_pre_mlp_s1_sm90_kernel(
    Ptr4 stack_ptrs,
    bf16_t const* __restrict__ partial,
    bf16_t const* __restrict__ addend,
    float const* __restrict__ mlp_q,
    bf16_t const* __restrict__ prev0,
    bf16_t const* __restrict__ prev1,
    float const* __restrict__ mlp_msg_w,
    float* __restrict__ dest_w,
    bf16_t* __restrict__ cat_1x,
    int32_t T,
    float eps) {
  constexpr int32_t N_SRC = N_STACK + 1;
  int32_t const t = static_cast<int32_t>(blockIdx.x);
  int32_t const by = static_cast<int32_t>(blockIdx.y);
  if (t >= T) return;
  int32_t const tid = static_cast<int32_t>(threadIdx.x);
  int32_t const lane = static_cast<int32_t>(device::get_lane_id());
  int32_t const warp = tid >> 5;
  int32_t const d0 = tid * kNormElems;
  int64_t const row_off = static_cast<int64_t>(t) * kD;
  int64_t const cat_off = static_cast<int64_t>(t) * (2 * kD);

  if (by == 1) {
    device::PDLWaitPrimary<true>();
    float const w0 = mlp_msg_w[static_cast<int64_t>(t) * 2];
    float const w1 = mlp_msg_w[static_cast<int64_t>(t) * 2 + 1];
    float p0[kNormElems];
    float p1[kNormElems];
    unpack_bf16x8(ld_bf16x8(prev0 + row_off + d0), p0);
    unpack_bf16x8(ld_bf16x8(prev1 + row_off + d0), p1);
    float m[kNormElems];
#pragma unroll
    for (int32_t i = 0; i < kNormElems; ++i)
      m[i] = w0 * p0[i] + w1 * p1[i];
    __shared__ float s_r9[kNormWarps];
    float const rstd = compute_rstd_block9(m, eps, warp, lane, s_r9);
    device::PDLTriggerSecondary<true>();
    float out_f[kNormElems];
#pragma unroll
    for (int32_t i = 0; i < kNormElems; ++i)
      out_f[i] = __fmul_rn(m[i], rstd);
    st_bf16x8(cat_1x + cat_off + kD + d0, pack_bf16x8(out_f));
    return;
  }

  float qv[kNormElems];
  ldg_f32x8(mlp_q + d0, qv);
  device::PDLWaitPrimary<true>();

  uint4 s_raw[N_STACK];
  float last_x[kNormElems];
  float sum_sq[N_SRC];
  float dots[N_SRC];
#pragma unroll
  for (int32_t n = 0; n < N_STACK; ++n) {
    s_raw[n] = ld_bf16x8(stack_ptrs.p[n] + row_off + d0);
    float x[kNormElems];
    unpack_bf16x8(s_raw[n], x);
    float sq = 0.0f;
    float dp = 0.0f;
#pragma unroll
    for (int32_t i = 0; i < kNormElems; ++i) {
      sq += x[i] * x[i];
      dp += qv[i] * x[i];
    }
    sum_sq[n] = sq;
    dots[n] = dp;
  }
  {
    unpack_bf16x8(ld_bf16x8(partial + row_off + d0), last_x);
    if constexpr (HAS_ADDEND) {
      float ax[kNormElems];
      unpack_bf16x8(ld_bf16x8(addend + row_off + d0), ax);
#pragma unroll
      for (int32_t i = 0; i < kNormElems; ++i)
        last_x[i] = __fadd_rn(last_x[i], ax[i]);
    }
    float sq = 0.0f;
    float dp = 0.0f;
#pragma unroll
    for (int32_t i = 0; i < kNormElems; ++i) {
      sq += last_x[i] * last_x[i];
      dp += qv[i] * last_x[i];
    }
    sum_sq[N_STACK] = sq;
    dots[N_STACK] = dp;
  }

  __shared__ float s_red[kNormWarps][2 * N_SRC];
  __shared__ float s_w[N_SRC];
#pragma unroll
  for (int32_t n = 0; n < N_SRC; ++n) {
    float const vs = device::warp::reduce_sum(sum_sq[n]);
    float const vd = device::warp::reduce_sum(dots[n]);
    if (lane == 0) {
      s_red[warp][n] = vs;
      s_red[warp][N_SRC + n] = vd;
    }
  }
  __syncthreads();

  if (warp == 0) {
    float inv_rms[N_SRC];
    float logits[N_SRC];
#pragma unroll
    for (int32_t n = 0; n < N_SRC; ++n) {
      float const vs = device::warp::reduce_sum((lane < kNormWarps) ? s_red[lane][n] : 0.0f);
      inv_rms[n] = rsqrt_approx_f32(__fadd_rn(__fmul_rn(vs, kInvD), eps));
      float const vd = device::warp::reduce_sum((lane < kNormWarps) ? s_red[lane][N_SRC + n] : 0.0f);
      logits[n] = vd * inv_rms[n];
    }
    if (lane == 0) {
      float max_l = logits[0];
#pragma unroll
      for (int32_t n = 1; n < N_SRC; ++n)
        max_l = fmaxf(max_l, logits[n]);
      float exps[N_SRC];
      float sum_e = 0.0f;
#pragma unroll
      for (int32_t n = 0; n < N_SRC; ++n) {
        exps[n] = expf(logits[n] - max_l);
        sum_e += exps[n];
      }
      float const inv_sum = 1.0f / sum_e;
      float* dw = dest_w + static_cast<int64_t>(t) * N_SRC;
#pragma unroll
      for (int32_t n = 0; n < N_SRC; ++n) {
        float const wn = exps[n] * inv_rms[n] * inv_sum;
        s_w[n] = wn;
        dw[n] = wn;
      }
    }
  }
  __syncthreads();

  float mix[kNormElems];
  float const wl = s_w[N_STACK];
#pragma unroll
  for (int32_t i = 0; i < kNormElems; ++i)
    mix[i] = wl * last_x[i];
#pragma unroll
  for (int32_t n = 0; n < N_STACK; ++n) {
    float const wn = s_w[n];
    float sx[kNormElems];
    unpack_bf16x8(s_raw[n], sx);
#pragma unroll
    for (int32_t i = 0; i < kNormElems; ++i)
      mix[i] += wn * sx[i];
  }
  __shared__ float s_r9[kNormWarps];
  float const rstd = compute_rstd_block9(mix, eps, warp, lane, s_r9);
  device::PDLTriggerSecondary<true>();
  float out_f[kNormElems];
#pragma unroll
  for (int32_t i = 0; i < kNormElems; ++i)
    out_f[i] = __fmul_rn(mix[i], rstd);
  st_bf16x8(cat_1x + cat_off + d0, pack_bf16x8(out_f));
}

// Decode Stage 2 controller down-projection (M <= 64):
//   BN = 8 (full mma.m16n8k16 N-width), 8 warps along K (K_STEP = 512, 9 exact steps for K = 4608),
//   M_TILE = 16 per CTA.
//   SPLIT_INPUT == true reads norm_dest [1 or 3, M, 2304] for k < 2304 and norm_msg [3, M, 2304]
//   for k >= 2304, avoiding any 3x broadcast copy for SWA layers.
template <bool M_LE_8, bool SPLIT_INPUT, bool IS_SWA>
__global__ void __launch_bounds__(kGemmBlock, 4) ctrl_down_sm90_kernel(
    bf16_t const* __restrict__ in_a,
    bf16_t const* __restrict__ in_b,
    bf16_t const* __restrict__ W_down,
    bf16_t* __restrict__ h_out,
    int32_t M) {
  constexpr int32_t BN = 8;
  constexpr int32_t WARPS_K = 8;
  constexpr int32_t K = 2 * kD;
  constexpr int32_t K_STEP = 64 * WARPS_K;

  int32_t const n_tile = static_cast<int32_t>(blockIdx.x);
  int32_t const m_tile = static_cast<int32_t>(blockIdx.y);
  int32_t const s = static_cast<int32_t>(blockIdx.z);
  int32_t const tid = static_cast<int32_t>(threadIdx.x);
  int32_t const warp = tid >> 5;
  int32_t const lane = static_cast<int32_t>(device::get_lane_id());
  int32_t const g = lane >> 2;
  int32_t const t = lane & 3;
  int32_t const n_base = n_tile * BN;
  int32_t const n_row = n_base + g;
  int32_t const m0 = m_tile * 16 + g;
  int32_t const m1 = m0 + 8;

  bf16_t const* W = W_down + static_cast<int64_t>(s) * kRank * K;
  bf16_t const* w_base = W + static_cast<int64_t>(n_row) * K + t * 16;
  bf16_t* C = h_out + static_cast<int64_t>(s) * M * kRank;

  bf16_t const* a_dest = nullptr;
  bf16_t const* a_msg = nullptr;
  bf16_t const* a_cat = nullptr;
  if constexpr (SPLIT_INPUT) {
    int64_t const dest_stream = IS_SWA ? 0 : static_cast<int64_t>(s);
    a_dest = in_a + dest_stream * M * kD + t * 16;
    a_msg = in_b + static_cast<int64_t>(s) * M * kD + t * 16;
  } else {
    a_cat = in_a + static_cast<int64_t>(s) * M * K + t * 16;
  }

  int32_t const k0 = warp * 64;
  // Prefetch the first weight tile while waiting on Stage 1.
  u32x8 w_cur = ld_w_v8(w_base + k0);
  device::PDLWaitPrimary<true>();
  device::PDLTriggerSecondary<true>();

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int32_t k = k0; k < K; k += K_STEP) {
    int32_t const k_next = k + K_STEP;
    u32x8 const w_nxt = (k_next < K) ? ld_w_v8(w_base + k_next) : u32x8{};
    u32x8 x0{};
    u32x8 x1{};
    if constexpr (SPLIT_INPUT) {
      // k = warp * 64 + iter * 512 is warp-uniform and never straddles kD (2304 = 36 * 64).
      bf16_t const* a_base = (k < kD) ? (a_dest + k) : (a_msg + (k - kD));
      if (m0 < M) x0 = ld_x_v8(a_base + static_cast<int64_t>(m0) * kD);
      if constexpr (!M_LE_8) {
        if (m1 < M) x1 = ld_x_v8(a_base + static_cast<int64_t>(m1) * kD);
      }
    } else {
      if (m0 < M) x0 = ld_x_v8(a_cat + static_cast<int64_t>(m0) * K + k);
      if constexpr (!M_LE_8) {
        if (m1 < M) x1 = ld_x_v8(a_cat + static_cast<int64_t>(m1) * K + k);
      }
    }
    mma_v8(acc, x0, x1, w_cur);
    w_cur = w_nxt;
  }

  __shared__ float4 s_red[WARPS_K - 1][32];
  if (warp > 0) {
    s_red[warp - 1][lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  }
  __syncthreads();

  if (warp == 0) {
#pragma unroll
    for (int32_t w = 0; w < WARPS_K - 1; ++w) {
      float4 const v = s_red[w][lane];
      acc[0] += v.x;
      acc[1] += v.y;
      acc[2] += v.z;
      acc[3] += v.w;
    }
    int32_t const col0 = n_base + 2 * t;
    if (m0 < M) {
      *reinterpret_cast<bf16x2_t*>(C + static_cast<int64_t>(m0) * kRank + col0) = __floats2bfloat162_rn(acc[0], acc[1]);
    }
    if constexpr (!M_LE_8) {
      if (m1 < M) {
        *reinterpret_cast<bf16x2_t*>(C + static_cast<int64_t>(m1) * kRank + col0) =
            __floats2bfloat162_rn(acc[2], acc[3]);
      }
    }
  }
}

// Decode / Medium Stage 3 controller up-projection (M <= 256):
//   0 B shared memory, each CTA loads W[64, 64] once into registers and reuses it across
//   M_TILES * 16 rows (at M = 64 with M_TILES = 4, W_forget/W_gain are read once).
template <int32_t M_TILES, bool M_LE_8>
__global__ void __launch_bounds__(kGemmBlock, 4) ctrl_up_k64_sm90_kernel(
    bf16_t const* __restrict__ h,
    bf16_t const* __restrict__ W_forget,
    bf16_t const* __restrict__ W_gain,
    float* __restrict__ fg_out,
    int32_t M) {
  int32_t const warp = static_cast<int32_t>(threadIdx.x >> 5);
  int32_t const lane = static_cast<int32_t>(device::get_lane_id());
  int32_t const g = lane >> 2;
  int32_t const t = lane & 3;
  int32_t const n_base = static_cast<int32_t>(blockIdx.x) * 64 + warp * 8;
  int32_t const m_block = static_cast<int32_t>(blockIdx.y >> 1);
  int32_t const is_gain = static_cast<int32_t>(blockIdx.y & 1);
  int32_t const s = static_cast<int32_t>(blockIdx.z);
  int32_t const m_start = m_block * (M_TILES * 16);

  // Prefetch static weight tile before waiting on Stage 2.
  bf16_t const* W = (is_gain ? W_gain : W_forget) + static_cast<int64_t>(s) * kD * kRank;
  u32x8 const w = ld_w_v8(W + static_cast<int64_t>(n_base + g) * kRank + t * 16);

  device::PDLWaitPrimary<true>();
  device::PDLTriggerSecondary<true>();

  bf16_t const* A = h + static_cast<int64_t>(s) * M * kRank + t * 16;
  float* C = fg_out + static_cast<int64_t>(s) * M * (2 * kD) + (is_gain ? kD : 0);
  int32_t const col0 = n_base + 2 * t;
#pragma unroll
  for (int32_t mt = 0; mt < M_TILES; ++mt) {
    int32_t const m0 = m_start + mt * 16 + g;
    if (m_start + mt * 16 >= M) break;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    u32x8 const x0 = (m0 < M) ? ld_x_v8(A + static_cast<int64_t>(m0) * kRank) : u32x8{};
    u32x8 x1{};
    if constexpr (!M_LE_8) {
      int32_t const m1 = m0 + 8;
      if (m1 < M) x1 = ld_x_v8(A + static_cast<int64_t>(m1) * kRank);
    }
    mma_v8(acc, x0, x1, w);
    if (m0 < M) {
      *reinterpret_cast<float2*>(C + static_cast<int64_t>(m0) * (2 * kD) + col0) = make_float2(acc[0], acc[1]);
    }
    if constexpr (!M_LE_8) {
      int32_t const m1 = m0 + 8;
      if (m1 < M) {
        *reinterpret_cast<float2*>(C + static_cast<int64_t>(m1) * (2 * kD) + col0) = make_float2(acc[2], acc[3]);
      }
    }
  }
}

// Decode / Medium Stage 4: reconstruct dest & msg from BF16 source blocks + compact weights
// (overlapped BEFORE PDLWaitPrimary while ctrl_up_k64 finishes), apply MUFU.TANH merge +
// RMSNorm -> BF16.
template <int32_t N_STACK, bool HAS_ADDEND, bool IS_LOCAL>
__global__ void __launch_bounds__(kNormBlock, 4) ctrl_merge_rmsnorm_sm90_kernel(
    Ptr4 stack_ptrs,
    bf16_t const* __restrict__ partial,
    bf16_t const* __restrict__ addend,
    bf16_t const* __restrict__ prev0,
    bf16_t const* __restrict__ prev1,
    float const* __restrict__ dest_w,
    float const* __restrict__ msg_w,
    float const* __restrict__ fg_f32,
    bf16_t const* __restrict__ norm_w,
    bf16_t* __restrict__ out_bf16,
    int64_t norm_stride,
    int32_t T,
    float norm_eps) {
  constexpr int32_t N_SRC = N_STACK + 1;
  int32_t const t = static_cast<int32_t>(blockIdx.x);
  int32_t const s = static_cast<int32_t>(blockIdx.y);
  if (t >= T) return;
  int32_t const tid = static_cast<int32_t>(threadIdx.x);
  int32_t const lane = static_cast<int32_t>(device::get_lane_id());
  int32_t const warp = tid >> 5;
  int32_t const d0 = tid * kNormElems;
  int64_t const T64 = static_cast<int64_t>(T);
  int64_t const row_off = static_cast<int64_t>(t) * kD;

  // All source blocks, weights (from Stage 1, completed before Stage 3 triggered PDL),
  // and norm_w are ready before ctrl_up_k64 finishes -> reconstruct ahead of PDLWaitPrimary.
  int64_t const q_idx = IS_LOCAL ? 0 : static_cast<int64_t>(s);
  float const* dw = dest_w + (q_idx * T64 + t) * N_SRC;
  float const* mw = msg_w + (static_cast<int64_t>(s) * T64 + t) * 2;
  uint4 const nw_raw = ldg_bf16x8(norm_w + static_cast<int64_t>(s) * norm_stride + d0);

  float in_v[kNormElems];
  {
    float px[kNormElems];
    unpack_bf16x8(ld_bf16x8(partial + row_off + d0), px);
    if constexpr (HAS_ADDEND) {
      float ax[kNormElems];
      unpack_bf16x8(ld_bf16x8(addend + row_off + d0), ax);
#pragma unroll
      for (int32_t i = 0; i < kNormElems; ++i)
        px[i] = __fadd_rn(px[i], ax[i]);
    }
    float const wl = dw[N_STACK];
#pragma unroll
    for (int32_t i = 0; i < kNormElems; ++i)
      in_v[i] = wl * px[i];
  }
#pragma unroll
  for (int32_t n = 0; n < N_STACK; ++n) {
    float sx[kNormElems];
    unpack_bf16x8(ld_bf16x8(stack_ptrs.p[n] + row_off + d0), sx);
    float const wn = dw[n];
#pragma unroll
    for (int32_t i = 0; i < kNormElems; ++i)
      in_v[i] += wn * sx[i];
  }

  float msg_v[kNormElems];
  {
    float p0[kNormElems];
    float p1[kNormElems];
    unpack_bf16x8(ld_bf16x8(prev0 + row_off + d0), p0);
    unpack_bf16x8(ld_bf16x8(prev1 + row_off + d0), p1);
    float const mw0 = mw[0];
    float const mw1 = mw[1];
#pragma unroll
    for (int32_t i = 0; i < kNormElems; ++i)
      msg_v[i] = mw0 * p0[i] + mw1 * p1[i];
  }

  device::PDLWaitPrimary<true>();

  float const* fg_row = fg_f32 + (static_cast<int64_t>(s) * T64 + t) * (2 * kD);
  float f_v[kNormElems];
  float g_v[kNormElems];
  ldcs_f32x8(fg_row + d0, f_v);
  ldcs_f32x8(fg_row + kD + d0, g_v);

  float merged[kNormElems];
#pragma unroll
  for (int32_t i = 0; i < kNormElems; ++i) {
    float const wf = tanh_approx_f32(f_v[i]);
    float const wg = tanh_approx_f32(g_v[i]);
    merged[i] = __fadd_rn(__fmul_rn(__fsub_rn(1.0f, wf), in_v[i]), __fmul_rn(wg, msg_v[i]));
  }

  __shared__ float s_r9[kNormWarps];
  float const rstd = compute_rstd_block9(merged, norm_eps, warp, lane, s_r9);
  device::PDLTriggerSecondary<true>();

  float nw[kNormElems];
  unpack_bf16x8(nw_raw, nw);
  float out_f[kNormElems];
#pragma unroll
  for (int32_t i = 0; i < kNormElems; ++i) {
    out_f[i] = __fmul_rn(__fmul_rn(merged[i], rstd), nw[i]);
  }
  st_bf16x8(out_bf16 + (static_cast<int64_t>(s) * T64 + t) * kD + d0, pack_bf16x8(out_f));
}

// Prefill Stage 4: high-occupancy vectorized FP32 -> BF16 RMSNorm supporting
// both shared [1, 2304] and per-stream [3, 2304] weights in a single launch.
__global__ void __launch_bounds__(kNormBlock, 6) rmsnorm_f32_to_bf16_sm90_kernel(
    float const* __restrict__ in_f32,
    bf16_t const* __restrict__ norm_w,
    bf16_t* __restrict__ out_bf16,
    int64_t norm_stride,
    int32_t T,
    float norm_eps) {
  int32_t const t = static_cast<int32_t>(blockIdx.x);
  int32_t const s = static_cast<int32_t>(blockIdx.y);
  if (t >= T) return;
  int32_t const tid = static_cast<int32_t>(threadIdx.x);
  int32_t const lane = static_cast<int32_t>(device::get_lane_id());
  int32_t const warp = tid >> 5;
  int32_t const d0 = tid * kNormElems;
  int64_t const elem_off = (static_cast<int64_t>(s) * T + t) * kD + d0;

  uint4 const nw_raw = ldg_bf16x8(norm_w + static_cast<int64_t>(s) * norm_stride + d0);
  device::PDLWaitPrimary<true>();

  float x[kNormElems];
  ld_f32x8(in_f32 + elem_off, x);

  __shared__ float s_r9[kNormWarps];
  float const rstd = compute_rstd_block9(x, norm_eps, warp, lane, s_r9);
  device::PDLTriggerSecondary<true>();

  float nw[kNormElems];
  unpack_bf16x8(nw_raw, nw);
  float out_f[kNormElems];
#pragma unroll
  for (int32_t i = 0; i < kNormElems; ++i) {
    out_f[i] = __fmul_rn(__fmul_rn(x[i], rstd), nw[i]);
  }
  st_bf16x8(out_bf16 + elem_off, pack_bf16x8(out_f));
}

/**
 * \brief Fused Block Attention Residuals (normalize_values=True) + RMSNorm to BF16 (SM90).
 */
inline void attn_res_norm_bf16(
    tvm::ffi::Optional<tvm::ffi::TensorView> b0,
    tvm::ffi::Optional<tvm::ffi::TensorView> b1,
    tvm::ffi::Optional<tvm::ffi::TensorView> b2,
    tvm::ffi::Optional<tvm::ffi::TensorView> b3,
    tvm::ffi::TensorView partial,
    tvm::ffi::Optional<tvm::ffi::TensorView> addend,
    tvm::ffi::TensorView queries,
    tvm::ffi::TensorView norm_w,
    tvm::ffi::TensorView out,
    double eps,
    double norm_eps) {
  auto T = host::SymbolicSize{"tokens"};
  auto num_q_sym = host::SymbolicSize{"num_queries"};
  auto device = host::SymbolicDevice{};
  device.set_options<kDLCUDA>();

  host::TensorMatcher({T, kD}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(partial);
  if (addend.has_value()) {
    host::TensorMatcher({T, kD}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(addend.value());
  }
  host::TensorMatcher({num_q_sym, kD}).with_dtype<fp32_t>().with_device(device).ensure_alignment(16).verify(queries);
  host::TensorMatcher({num_q_sym, kD}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(norm_w);
  host::TensorMatcher({num_q_sym, T, kD}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(out);

  tvm::ffi::Optional<tvm::ffi::TensorView> const blocks[4] = {b0, b1, b2, b3};
  Ptr4 sp{};
  int32_t const n_stack = verify_stack_blocks(blocks, 4, T, device, sp);

  int64_t const tokens = T.unwrap();
  int64_t const num_q = num_q_sym.unwrap();
  CHECK_HOST(tokens >= 0 && tokens <= std::numeric_limits<int32_t>::max())
      << "attn_res_norm_bf16: invalid token count " << tokens;
  CHECK_HOST(num_q == 1 || num_q == 3) << "attn_res_norm_bf16: requires num_q in {1, 3}, got " << num_q;
  if (tokens == 0) return;

  int64_t const out_q_stride = tokens * kD;
  bf16_t const* add_p = addend.has_value() ? static_cast<bf16_t const*>(addend.value().data_ptr()) : nullptr;

  dim3 const grid(static_cast<uint32_t>(tokens), 1u, 1u);
  auto go = [&](auto fn) {
    host::LaunchKernel(grid, kNormBlock, device.unwrap())
        .enable_pdl(true)(
            fn,
            sp,
            static_cast<bf16_t const*>(partial.data_ptr()),
            add_p,
            static_cast<float const*>(queries.data_ptr()),
            static_cast<bf16_t const*>(norm_w.data_ptr()),
            static_cast<bf16_t*>(out.data_ptr()),
            out_q_stride,
            static_cast<int32_t>(tokens),
            static_cast<float>(eps),
            static_cast<float>(norm_eps));
  };

  if (num_q == 1) {
    if (add_p == nullptr) {
      if (n_stack == 0)
        go(attn_res_norm_sm90_kernel<false, 0, 1>);
      else if (n_stack == 1)
        go(attn_res_norm_sm90_kernel<false, 1, 1>);
      else if (n_stack == 2)
        go(attn_res_norm_sm90_kernel<false, 2, 1>);
      else if (n_stack == 3)
        go(attn_res_norm_sm90_kernel<false, 3, 1>);
      else
        go(attn_res_norm_sm90_kernel<false, 4, 1>);
    } else {
      if (n_stack == 0)
        go(attn_res_norm_sm90_kernel<true, 0, 1>);
      else if (n_stack == 1)
        go(attn_res_norm_sm90_kernel<true, 1, 1>);
      else if (n_stack == 2)
        go(attn_res_norm_sm90_kernel<true, 2, 1>);
      else if (n_stack == 3)
        go(attn_res_norm_sm90_kernel<true, 3, 1>);
      else
        go(attn_res_norm_sm90_kernel<true, 4, 1>);
    }
  } else {
    if (add_p == nullptr) {
      if (n_stack == 0)
        go(attn_res_norm_sm90_kernel<false, 0, 3>);
      else if (n_stack == 1)
        go(attn_res_norm_sm90_kernel<false, 1, 3>);
      else if (n_stack == 2)
        go(attn_res_norm_sm90_kernel<false, 2, 3>);
      else if (n_stack == 3)
        go(attn_res_norm_sm90_kernel<false, 3, 3>);
      else
        go(attn_res_norm_sm90_kernel<false, 4, 3>);
    } else {
      if (n_stack == 0)
        go(attn_res_norm_sm90_kernel<true, 0, 3>);
      else if (n_stack == 1)
        go(attn_res_norm_sm90_kernel<true, 1, 3>);
      else if (n_stack == 2)
        go(attn_res_norm_sm90_kernel<true, 2, 3>);
      else if (n_stack == 3)
        go(attn_res_norm_sm90_kernel<true, 3, 3>);
      else
        go(attn_res_norm_sm90_kernel<true, 4, 3>);
    }
  }
}

/**
 * \brief Looped pre-attention Stage 1 (SM90): writes compact softmax weights + pre-normed BF16 inputs.
 */
inline void loop_pre_attn_s1(
    tvm::ffi::Optional<tvm::ffi::TensorView> b0,
    tvm::ffi::Optional<tvm::ffi::TensorView> b1,
    tvm::ffi::Optional<tvm::ffi::TensorView> b2,
    tvm::ffi::TensorView partial,
    tvm::ffi::TensorView attn_q,
    tvm::ffi::TensorView prev0,
    tvm::ffi::TensorView prev1,
    tvm::ffi::TensorView cross_q,
    tvm::ffi::TensorView dest_w,
    tvm::ffi::TensorView msg_w,
    tvm::ffi::TensorView out_a,
    tvm::ffi::Optional<tvm::ffi::TensorView> out_b,
    int64_t is_local,
    double eps) {
  auto T = host::SymbolicSize{"tokens"};
  auto device = host::SymbolicDevice{};
  device.set_options<kDLCUDA>();
  int64_t const q_streams = is_local ? 1 : 3;

  host::TensorMatcher({T, kD})  //
      .with_dtype<bf16_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(partial)
      .verify(prev0)
      .verify(prev1);
  host::TensorMatcher({q_streams, kD}).with_dtype<fp32_t>().with_device(device).ensure_alignment(16).verify(attn_q);
  host::TensorMatcher({4, kD}).with_dtype<fp32_t>().with_device(device).ensure_alignment(16).verify(cross_q);

  tvm::ffi::Optional<tvm::ffi::TensorView> const blocks[3] = {b0, b1, b2};
  Ptr4 sp{};
  int32_t const n_stack = verify_stack_blocks(blocks, 3, T, device, sp);
  CHECK_HOST(n_stack >= 1 && n_stack <= 3) << "loop_pre_attn_s1: requires 1 <= n_stack <= 3, got " << n_stack;

  int64_t const n_src = static_cast<int64_t>(n_stack) + 1;
  host::TensorMatcher({q_streams, T, n_src})
      .with_dtype<fp32_t>()
      .with_device(device)
      .ensure_alignment(4)
      .verify(dest_w);
  host::TensorMatcher({4, T, 2}).with_dtype<fp32_t>().with_device(device).ensure_alignment(4).verify(msg_w);

  bool const write_cat = !out_b.has_value();
  bf16_t* ptr_a = nullptr;
  bf16_t* ptr_b = nullptr;
  if (write_cat) {
    host::TensorMatcher({3, T, 2 * kD}).with_dtype<bf16_t>().with_device(device).ensure_alignment(32).verify(out_a);
    ptr_a = static_cast<bf16_t*>(out_a.data_ptr());
    ptr_b = ptr_a;
  } else {
    host::TensorMatcher({q_streams, T, kD}).with_dtype<bf16_t>().with_device(device).ensure_alignment(32).verify(out_a);
    host::TensorMatcher({3, T, kD}).with_dtype<bf16_t>().with_device(device).ensure_alignment(32).verify(out_b.value());
    ptr_a = static_cast<bf16_t*>(out_a.data_ptr());
    ptr_b = static_cast<bf16_t*>(out_b.value().data_ptr());
  }

  int64_t const tokens = T.unwrap();
  CHECK_HOST(tokens >= 0 && tokens <= std::numeric_limits<int32_t>::max())
      << "loop_pre_attn_s1: invalid token count " << tokens;
  if (tokens == 0) return;

  dim3 const grid(static_cast<uint32_t>(tokens), 2u, 1u);
  auto go = [&](auto fn) {
    host::LaunchKernel(grid, kNormBlock, device.unwrap())
        .enable_pdl(true)(
            fn,
            sp,
            static_cast<bf16_t const*>(partial.data_ptr()),
            static_cast<float const*>(attn_q.data_ptr()),
            static_cast<bf16_t const*>(prev0.data_ptr()),
            static_cast<bf16_t const*>(prev1.data_ptr()),
            static_cast<float const*>(cross_q.data_ptr()),
            static_cast<float*>(dest_w.data_ptr()),
            static_cast<float*>(msg_w.data_ptr()),
            ptr_a,
            ptr_b,
            static_cast<int32_t>(tokens),
            static_cast<float>(eps));
  };

  if (write_cat) {
    if (is_local) {
      if (n_stack == 1)
        go(loop_pre_attn_s1_sm90_kernel<1, true, true>);
      else if (n_stack == 2)
        go(loop_pre_attn_s1_sm90_kernel<2, true, true>);
      else
        go(loop_pre_attn_s1_sm90_kernel<3, true, true>);
    } else {
      if (n_stack == 1)
        go(loop_pre_attn_s1_sm90_kernel<1, false, true>);
      else if (n_stack == 2)
        go(loop_pre_attn_s1_sm90_kernel<2, false, true>);
      else
        go(loop_pre_attn_s1_sm90_kernel<3, false, true>);
    }
  } else {
    if (is_local) {
      if (n_stack == 1)
        go(loop_pre_attn_s1_sm90_kernel<1, true, false>);
      else if (n_stack == 2)
        go(loop_pre_attn_s1_sm90_kernel<2, true, false>);
      else
        go(loop_pre_attn_s1_sm90_kernel<3, true, false>);
    } else {
      if (n_stack == 1)
        go(loop_pre_attn_s1_sm90_kernel<1, false, false>);
      else if (n_stack == 2)
        go(loop_pre_attn_s1_sm90_kernel<2, false, false>);
      else
        go(loop_pre_attn_s1_sm90_kernel<3, false, false>);
    }
  }
}

/**
 * \brief Looped pre-MLP Stage 1 (SM90): writes dest_w and concatenated pre-normed [dest, msg] BF16.
 */
inline void loop_pre_mlp_s1(
    tvm::ffi::Optional<tvm::ffi::TensorView> b0,
    tvm::ffi::Optional<tvm::ffi::TensorView> b1,
    tvm::ffi::Optional<tvm::ffi::TensorView> b2,
    tvm::ffi::TensorView partial,
    tvm::ffi::Optional<tvm::ffi::TensorView> addend,
    tvm::ffi::TensorView mlp_q,
    tvm::ffi::TensorView prev0,
    tvm::ffi::TensorView prev1,
    tvm::ffi::TensorView mlp_msg_w,
    tvm::ffi::TensorView dest_w,
    tvm::ffi::TensorView cat_1x,
    double eps) {
  auto T = host::SymbolicSize{"tokens"};
  auto device = host::SymbolicDevice{};
  device.set_options<kDLCUDA>();

  host::TensorMatcher({T, kD})  //
      .with_dtype<bf16_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(partial)
      .verify(prev0)
      .verify(prev1);
  if (addend.has_value()) {
    host::TensorMatcher({T, kD}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(addend.value());
  }
  host::TensorMatcher({1, kD}).with_dtype<fp32_t>().with_device(device).ensure_alignment(16).verify(mlp_q);
  host::TensorMatcher({T, 2}).with_dtype<fp32_t>().with_device(device).ensure_alignment(4).verify(mlp_msg_w);
  host::TensorMatcher({1, T, 2 * kD}).with_dtype<bf16_t>().with_device(device).ensure_alignment(32).verify(cat_1x);

  tvm::ffi::Optional<tvm::ffi::TensorView> const blocks[3] = {b0, b1, b2};
  Ptr4 sp{};
  int32_t const n_stack = verify_stack_blocks(blocks, 3, T, device, sp);
  CHECK_HOST(n_stack >= 1 && n_stack <= 3) << "loop_pre_mlp_s1: requires 1 <= n_stack <= 3, got " << n_stack;

  int64_t const n_src = static_cast<int64_t>(n_stack) + 1;
  host::TensorMatcher({1, T, n_src}).with_dtype<fp32_t>().with_device(device).ensure_alignment(4).verify(dest_w);

  int64_t const tokens = T.unwrap();
  CHECK_HOST(tokens >= 0 && tokens <= std::numeric_limits<int32_t>::max())
      << "loop_pre_mlp_s1: invalid token count " << tokens;
  if (tokens == 0) return;

  bf16_t const* add_p = addend.has_value() ? static_cast<bf16_t const*>(addend.value().data_ptr()) : nullptr;
  dim3 const grid(static_cast<uint32_t>(tokens), 2u, 1u);
  auto go = [&](auto fn) {
    host::LaunchKernel(grid, kNormBlock, device.unwrap())
        .enable_pdl(true)(
            fn,
            sp,
            static_cast<bf16_t const*>(partial.data_ptr()),
            add_p,
            static_cast<float const*>(mlp_q.data_ptr()),
            static_cast<bf16_t const*>(prev0.data_ptr()),
            static_cast<bf16_t const*>(prev1.data_ptr()),
            static_cast<float const*>(mlp_msg_w.data_ptr()),
            static_cast<float*>(dest_w.data_ptr()),
            static_cast<bf16_t*>(cat_1x.data_ptr()),
            static_cast<int32_t>(tokens),
            static_cast<float>(eps));
  };
  if (add_p == nullptr) {
    if (n_stack == 1)
      go(loop_pre_mlp_s1_sm90_kernel<false, 1>);
    else if (n_stack == 2)
      go(loop_pre_mlp_s1_sm90_kernel<false, 2>);
    else
      go(loop_pre_mlp_s1_sm90_kernel<false, 3>);
  } else {
    if (n_stack == 1)
      go(loop_pre_mlp_s1_sm90_kernel<true, 1>);
    else if (n_stack == 2)
      go(loop_pre_mlp_s1_sm90_kernel<true, 2>);
    else
      go(loop_pre_mlp_s1_sm90_kernel<true, 3>);
  }
}

/**
 * \brief Decode Stage 2 controller down GEMM (M <= 64, SM90).
 */
inline void ctrl_down_decode(
    tvm::ffi::TensorView in_a,
    tvm::ffi::Optional<tvm::ffi::TensorView> in_b,
    tvm::ffi::TensorView down,
    tvm::ffi::TensorView h_out,
    int64_t is_swa) {
  auto S = host::SymbolicSize{"streams"};
  auto M = host::SymbolicSize{"tokens"};
  auto device = host::SymbolicDevice{};
  device.set_options<kDLCUDA>();

  bool const split_input = in_b.has_value();
  host::TensorMatcher({S, kRank, 2 * kD}).with_dtype<bf16_t>().with_device(device).ensure_alignment(32).verify(down);
  host::TensorMatcher({S, M, kRank}).with_dtype<bf16_t>().with_device(device).ensure_alignment(32).verify(h_out);
  if (split_input) {
    int64_t const a_streams = is_swa ? 1 : S.unwrap();
    host::TensorMatcher({a_streams, M, kD}).with_dtype<bf16_t>().with_device(device).ensure_alignment(32).verify(in_a);
    host::TensorMatcher({S, M, kD}).with_dtype<bf16_t>().with_device(device).ensure_alignment(32).verify(in_b.value());
  } else {
    host::TensorMatcher({S, M, 2 * kD}).with_dtype<bf16_t>().with_device(device).ensure_alignment(32).verify(in_a);
  }

  int64_t const streams = S.unwrap();
  int64_t const tokens = M.unwrap();
  CHECK_HOST(streams == 1 || streams == 3) << "ctrl_down_decode: requires S in {1, 3}, got " << streams;
  CHECK_HOST(tokens >= 0 && tokens <= 64) << "ctrl_down_decode: requires 0 <= M <= 64, got " << tokens;
  if (tokens == 0) return;

  uint32_t const m_blocks = static_cast<uint32_t>((tokens + 15) / 16);
  dim3 const grid(static_cast<uint32_t>(kRank / 8), m_blocks, static_cast<uint32_t>(streams));
  bf16_t const* ptr_a = static_cast<bf16_t const*>(in_a.data_ptr());
  bf16_t const* ptr_b = split_input ? static_cast<bf16_t const*>(in_b.value().data_ptr()) : nullptr;

  auto go = [&](auto fn) {
    host::LaunchKernel(grid, kGemmBlock, device.unwrap())
        .enable_pdl(true)(
            fn,
            ptr_a,
            ptr_b,
            static_cast<bf16_t const*>(down.data_ptr()),
            static_cast<bf16_t*>(h_out.data_ptr()),
            static_cast<int32_t>(tokens));
  };

  if (tokens <= 8) {
    if (split_input) {
      if (is_swa)
        go(ctrl_down_sm90_kernel<true, true, true>);
      else
        go(ctrl_down_sm90_kernel<true, true, false>);
    } else {
      go(ctrl_down_sm90_kernel<true, false, false>);
    }
  } else {
    if (split_input) {
      if (is_swa)
        go(ctrl_down_sm90_kernel<false, true, true>);
      else
        go(ctrl_down_sm90_kernel<false, true, false>);
    } else {
      go(ctrl_down_sm90_kernel<false, false, false>);
    }
  }
}

/**
 * \brief Decode / Medium Stages 3-4 (M <= 256, SM90): ctrl_up_k64 + reconstruct-merge-RMSNorm.
 */
inline void ctrl_up_merge_rmsnorm(
    tvm::ffi::Optional<tvm::ffi::TensorView> b0,
    tvm::ffi::Optional<tvm::ffi::TensorView> b1,
    tvm::ffi::Optional<tvm::ffi::TensorView> b2,
    tvm::ffi::TensorView partial,
    tvm::ffi::Optional<tvm::ffi::TensorView> addend,
    tvm::ffi::TensorView prev0,
    tvm::ffi::TensorView prev1,
    tvm::ffi::TensorView dest_w,
    tvm::ffi::TensorView msg_w,
    tvm::ffi::TensorView h_buf,
    tvm::ffi::TensorView gain,
    tvm::ffi::TensorView forget,
    tvm::ffi::TensorView norm_w,
    tvm::ffi::TensorView fg_buf,
    tvm::ffi::TensorView out_bf16,
    int64_t is_local,
    double norm_eps) {
  auto S = host::SymbolicSize{"streams"};
  auto M = host::SymbolicSize{"tokens"};
  auto norm_S = host::SymbolicSize{"norm_streams"};
  auto device = host::SymbolicDevice{};
  device.set_options<kDLCUDA>();

  host::TensorMatcher({M, kD})  //
      .with_dtype<bf16_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(partial)
      .verify(prev0)
      .verify(prev1);
  if (addend.has_value()) {
    host::TensorMatcher({M, kD}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(addend.value());
  }
  tvm::ffi::Optional<tvm::ffi::TensorView> const blocks[3] = {b0, b1, b2};
  Ptr4 sp{};
  int32_t const n_stack = verify_stack_blocks(blocks, 3, M, device, sp);
  CHECK_HOST(n_stack >= 1 && n_stack <= 3) << "ctrl_up_merge_rmsnorm: requires 1 <= n_stack <= 3, got " << n_stack;

  host::TensorMatcher({S, M, kRank}).with_dtype<bf16_t>().with_device(device).ensure_alignment(32).verify(h_buf);
  host::TensorMatcher({S, kD, kRank})  //
      .with_dtype<bf16_t>()
      .with_device(device)
      .ensure_alignment(32)
      .verify(gain)
      .verify(forget);
  host::TensorMatcher({norm_S, kD}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(norm_w);
  host::TensorMatcher({S, M, 2 * kD}).with_dtype<fp32_t>().with_device(device).ensure_alignment(16).verify(fg_buf);
  host::TensorMatcher({S, M, kD}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(out_bf16);

  int64_t const streams = S.unwrap();
  int64_t const tokens = M.unwrap();
  int64_t const norm_streams = norm_S.unwrap();
  int64_t const q_streams = (is_local || streams == 1) ? 1 : streams;
  int64_t const n_src = static_cast<int64_t>(n_stack) + 1;
  host::TensorMatcher({q_streams, M, n_src})
      .with_dtype<fp32_t>()
      .with_device(device)
      .ensure_alignment(4)
      .verify(dest_w);
  host::TensorMatcher({S, M, 2}).with_dtype<fp32_t>().with_device(device).ensure_alignment(4).verify(msg_w);

  CHECK_HOST(streams == 1 || streams == 3) << "ctrl_up_merge_rmsnorm: requires S in {1, 3}, got " << streams;
  CHECK_HOST(tokens >= 0 && tokens <= 256) << "ctrl_up_merge_rmsnorm: requires 0 <= M <= 256, got " << tokens;
  CHECK_HOST(norm_streams == 1 || norm_streams == streams) << "ctrl_up_merge_rmsnorm: norm_w stream mismatch";
  if (tokens == 0) return;

  auto const dev = device.unwrap();
  auto const s_u32 = static_cast<uint32_t>(streams);
  auto const m_i32 = static_cast<int32_t>(tokens);

  if (tokens <= 8) {
    host::LaunchKernel(dim3(kD / 64, 2u, s_u32), kGemmBlock, dev)
        .enable_pdl(true)(
            ctrl_up_k64_sm90_kernel<1, true>,
            static_cast<bf16_t const*>(h_buf.data_ptr()),
            static_cast<bf16_t const*>(forget.data_ptr()),
            static_cast<bf16_t const*>(gain.data_ptr()),
            static_cast<float*>(fg_buf.data_ptr()),
            m_i32);
  } else if (tokens <= 16) {
    host::LaunchKernel(dim3(kD / 64, 2u, s_u32), kGemmBlock, dev)
        .enable_pdl(true)(
            ctrl_up_k64_sm90_kernel<1, false>,
            static_cast<bf16_t const*>(h_buf.data_ptr()),
            static_cast<bf16_t const*>(forget.data_ptr()),
            static_cast<bf16_t const*>(gain.data_ptr()),
            static_cast<float*>(fg_buf.data_ptr()),
            m_i32);
  } else if (tokens <= 32) {
    host::LaunchKernel(dim3(kD / 64, 2u, s_u32), kGemmBlock, dev)
        .enable_pdl(true)(
            ctrl_up_k64_sm90_kernel<2, false>,
            static_cast<bf16_t const*>(h_buf.data_ptr()),
            static_cast<bf16_t const*>(forget.data_ptr()),
            static_cast<bf16_t const*>(gain.data_ptr()),
            static_cast<float*>(fg_buf.data_ptr()),
            m_i32);
  } else {
    uint32_t const m_blocks = static_cast<uint32_t>((tokens + 63) / 64);
    host::LaunchKernel(dim3(kD / 64, m_blocks * 2u, s_u32), kGemmBlock, dev)
        .enable_pdl(true)(
            ctrl_up_k64_sm90_kernel<4, false>,
            static_cast<bf16_t const*>(h_buf.data_ptr()),
            static_cast<bf16_t const*>(forget.data_ptr()),
            static_cast<bf16_t const*>(gain.data_ptr()),
            static_cast<float*>(fg_buf.data_ptr()),
            m_i32);
  }

  int64_t const norm_stride = (norm_streams == 1) ? 0 : kD;
  bf16_t const* add_p = addend.has_value() ? static_cast<bf16_t const*>(addend.value().data_ptr()) : nullptr;
  bool const local_dest = (is_local != 0) || (streams == 1);

  dim3 const mgrid(static_cast<uint32_t>(tokens), s_u32, 1u);
  auto go_merge = [&](auto fn) {
    host::LaunchKernel(mgrid, kNormBlock, dev)
        .enable_pdl(true)(
            fn,
            sp,
            static_cast<bf16_t const*>(partial.data_ptr()),
            add_p,
            static_cast<bf16_t const*>(prev0.data_ptr()),
            static_cast<bf16_t const*>(prev1.data_ptr()),
            static_cast<float const*>(dest_w.data_ptr()),
            static_cast<float const*>(msg_w.data_ptr()),
            static_cast<float const*>(fg_buf.data_ptr()),
            static_cast<bf16_t const*>(norm_w.data_ptr()),
            static_cast<bf16_t*>(out_bf16.data_ptr()),
            norm_stride,
            m_i32,
            static_cast<float>(norm_eps));
  };

  if (add_p == nullptr) {
    if (local_dest) {
      if (n_stack == 1)
        go_merge(ctrl_merge_rmsnorm_sm90_kernel<1, false, true>);
      else if (n_stack == 2)
        go_merge(ctrl_merge_rmsnorm_sm90_kernel<2, false, true>);
      else
        go_merge(ctrl_merge_rmsnorm_sm90_kernel<3, false, true>);
    } else {
      if (n_stack == 1)
        go_merge(ctrl_merge_rmsnorm_sm90_kernel<1, false, false>);
      else if (n_stack == 2)
        go_merge(ctrl_merge_rmsnorm_sm90_kernel<2, false, false>);
      else
        go_merge(ctrl_merge_rmsnorm_sm90_kernel<3, false, false>);
    }
  } else {
    CHECK_HOST(local_dest) << "ctrl_up_merge_rmsnorm: addend requires single destination stream";
    if (n_stack == 1)
      go_merge(ctrl_merge_rmsnorm_sm90_kernel<1, true, true>);
    else if (n_stack == 2)
      go_merge(ctrl_merge_rmsnorm_sm90_kernel<2, true, true>);
    else
      go_merge(ctrl_merge_rmsnorm_sm90_kernel<3, true, true>);
  }
}

/**
 * \brief Prefill Stage 4 FP32 -> BF16 RMSNorm supporting shared [1, 2304] or per-stream [3, 2304] weights.
 */
inline void rmsnorm_f32_to_bf16(
    tvm::ffi::TensorView in_f32, tvm::ffi::TensorView norm_w, tvm::ffi::TensorView out_bf16, double norm_eps) {
  auto S = host::SymbolicSize{"streams"};
  auto T = host::SymbolicSize{"tokens"};
  auto norm_S = host::SymbolicSize{"norm_streams"};
  auto device = host::SymbolicDevice{};
  device.set_options<kDLCUDA>();

  host::TensorMatcher({S, T, kD}).with_dtype<fp32_t>().with_device(device).ensure_alignment(16).verify(in_f32);
  host::TensorMatcher({norm_S, kD}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(norm_w);
  host::TensorMatcher({S, T, kD}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(out_bf16);

  int64_t const streams = S.unwrap();
  int64_t const tokens = T.unwrap();
  int64_t const norm_streams = norm_S.unwrap();
  CHECK_HOST(streams == 1 || streams == 3) << "rmsnorm_f32_to_bf16: requires S in {1, 3}, got " << streams;
  CHECK_HOST(norm_streams == 1 || norm_streams == streams) << "rmsnorm_f32_to_bf16: norm_w stream mismatch";
  CHECK_HOST(tokens >= 0 && tokens <= std::numeric_limits<int32_t>::max())
      << "rmsnorm_f32_to_bf16: invalid token count " << tokens;
  if (tokens == 0) return;

  int64_t const norm_stride = (norm_streams == 1) ? 0 : kD;
  dim3 const grid(static_cast<uint32_t>(tokens), static_cast<uint32_t>(streams), 1u);
  host::LaunchKernel(grid, kNormBlock, device.unwrap())
      .enable_pdl(true)(
          rmsnorm_f32_to_bf16_sm90_kernel,
          static_cast<float const*>(in_f32.data_ptr()),
          static_cast<bf16_t const*>(norm_w.data_ptr()),
          static_cast<bf16_t*>(out_bf16.data_ptr()),
          norm_stride,
          static_cast<int32_t>(tokens),
          static_cast<float>(norm_eps));
}

}  // namespace sglang::inkling2_norm_ctrl_sm90
