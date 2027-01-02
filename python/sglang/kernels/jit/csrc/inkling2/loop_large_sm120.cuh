// SPDX-License-Identifier: Apache-2.0
//
// Large-token (prefill) loop controller input: AttnRes mix + cross-pass message
// mix + message controller + RMSNorm. BF16 blocks in, BF16 out, processed in
// CHUNK-token slices so every intermediate stays in L2 (no T-sized FP32 buffers).

#include "norm_ctrl_sm120.cuh"
#include <algorithm>
#include <cstdint>

#if !defined(USE_ROCM) && defined(SGL_CUDA_ARCH) && (SGL_CUDA_ARCH < 1200 || SGL_CUDA_ARCH >= 1300)
#error "loop_large_sm120.cuh requires SM12x (compute capability 12.x)"
#endif

namespace sglang::inkling2_norm_ctrl_sm120 {
namespace {
constexpr int32_t kGroupK = 1024;
constexpr int32_t kGroups = (2 * kD + kGroupK - 1) / kGroupK;
struct Src5 {
  bf16_t const* p[5];
};

// One [token, stream] row: normalized-value softmax mix of N sources (the last one
// plus an optional addend); writes the BF16 RMS-normalized mix and its weights.
template <bool ADD, int32_t N>
SGL_DEVICE void mix_row(
    Src5 const& src,
    bf16_t const* addend,
    float const* q_ptr,
    int64_t row_off,
    bf16_t* const* dst,
    int32_t ndst,
    float* w_out,
    float eps) {
  int32_t const tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  float x[N][kElems], qv[kElems];
#pragma unroll
  for (int32_t i = 0; i < kElems; ++i)
    qv[i] = __ldg(&q_ptr[tid + i * kBlock]);
#pragma unroll
  for (int32_t n = 0; n < N; ++n) {
    bf16_t const* s = src.p[n] + row_off;
#pragma unroll
    for (int32_t i = 0; i < kElems; ++i)
      x[n][i] = __bfloat162float(s[tid + i * kBlock]);
  }
  if constexpr (ADD) {
    bf16_t const* s = addend + row_off;
#pragma unroll
    for (int32_t i = 0; i < kElems; ++i)
      x[N - 1][i] = __fadd_rn(x[N - 1][i], __bfloat162float(s[tid + i * kBlock]));
  }
  __shared__ float s_red[kWarps][2 * N];
  __shared__ float s_w[N + 1];
#pragma unroll
  for (int32_t n = 0; n < N; ++n) {
    float sq = 0.f, dp = 0.f;
#pragma unroll
    for (int32_t i = 0; i < kElems; ++i) {
      sq = __fmaf_rn(x[n][i], x[n][i], sq);
      dp = __fmaf_rn(x[n][i], qv[i], dp);
    }
    sq = device::warp::reduce_sum(sq);
    dp = device::warp::reduce_sum(dp);
    if (lane == 0) {
      s_red[warp][2 * n] = sq;
      s_red[warp][2 * n + 1] = dp;
    }
  }
  __syncthreads();
  if (warp == 0) {
    float inv[N], lg[N];
#pragma unroll
    for (int32_t n = 0; n < N; ++n) {
      float const vs = device::warp::reduce_sum(lane < kWarps ? s_red[lane][2 * n] : 0.f);
      float const vd = device::warp::reduce_sum(lane < kWarps ? s_red[lane][2 * n + 1] : 0.f);
      inv[n] = rsqrt_approx_f32(__fadd_rn(__fmul_rn(vs, kInvD), eps));
      lg[n] = vd * inv[n];
    }
    if (lane == 0) {
      float ml = lg[0], se = 0.f;
#pragma unroll
      for (int32_t n = 1; n < N; ++n)
        ml = fmaxf(ml, lg[n]);
#pragma unroll
      for (int32_t n = 0; n < N; ++n) {
        float const e = expf(lg[n] - ml);
        se += e;
        s_w[n] = e * inv[n];
      }
      s_w[N] = 1.0f / se;
#pragma unroll
      for (int32_t n = 0; n <= N; ++n)
        w_out[n] = s_w[n];
    }
  }
  __syncthreads();
  float mix[kElems], sq = 0.f;
  float const is = s_w[N];
#pragma unroll
  for (int32_t i = 0; i < kElems; ++i) {
    float m = 0.f;
#pragma unroll
    for (int32_t n = 0; n < N; ++n)
      m = __fmaf_rn(s_w[n], x[n][i], m);
    mix[i] = __fmul_rn(m, is);
    sq = __fadd_rn(sq, __fmul_rn(mix[i], mix[i]));
  }
  sq = device::warp::reduce_sum(sq);
  __shared__ float s_r8[kWarps];
  if (lane == 0) s_r8[warp] = sq;
  __syncthreads();
  if (warp == 0) {
    float const v = device::warp::reduce_sum(lane < kWarps ? s_r8[lane] : 0.f);
    if (lane == 0) s_w[0] = rsqrt_approx_f32(__fadd_rn(__fdiv_rn(v, static_cast<float>(kD)), eps));
  }
  __syncthreads();
  float const rstd = s_w[0];
#pragma unroll
  for (int32_t i = 0; i < kElems; ++i) {
    bf16_t const y = __float2bfloat16_rn(__fmul_rn(mix[i], rstd));
    for (int32_t k = 0; k < ndst; ++k)
      dst[k][tid + i * kBlock] = y;
  }
}

}  // namespace

// grid (tokens, NQ messages + ND dests). cat: [NQ][C][2 kD]; w: [NQ][C][8] per side.
template <bool ADD, int32_t N>
__global__ void __launch_bounds__(256, 3) loop_large_mix_kernel(
    Src5 src,
    bf16_t const* addend,
    float const* dest_q,
    bf16_t const* prev0,
    bf16_t const* prev1,
    float const* cross_q,
    bf16_t* cat,
    float* w_dest,
    float* w_msg,
    int32_t t0,
    int32_t C,
    int32_t NQ,
    int32_t ND,
    float eps) {
  int32_t const t = blockIdx.x, by = blockIdx.y;
  int64_t const row_off = static_cast<int64_t>(t0 + t) * kD;
  bf16_t* dst[3];
  if (by < NQ) {
    Src5 s{};
    s.p[0] = prev0;
    s.p[1] = prev1;
    dst[0] = cat + (static_cast<int64_t>(by) * C + t) * (2 * kD) + kD;
    mix_row<false, 2>(
        s, nullptr, cross_q + static_cast<int64_t>(by) * kD, row_off, dst, 1, w_msg + (by * C + t) * 8, eps);
    return;
  }
  int32_t const q = by - NQ;
  int32_t const nd = ND == 1 ? NQ : 1;
  for (int32_t k = 0; k < nd; ++k)
    dst[k] = cat + (static_cast<int64_t>(q + k) * C + t) * (2 * kD);
  mix_row<ADD, N>(src, addend, dest_q + static_cast<int64_t>(q) * kD, row_off, dst, nd, w_dest + (q * C + t) * 8, eps);
}

// grid (ceil(C / 64), kGroups, NQ): partial[s][g][m][64] = cat[:, g*1024:(g+1)*1024] @ down^T.
__global__ void __launch_bounds__(256, 3)
    loop_large_down_kernel(bf16_t const* cat, bf16_t const* W_down, float* partial, int32_t C) {
  constexpr int32_t MT = 4, KS = 256;
  int32_t const warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  int32_t const m_base = blockIdx.x * 16 * MT, grp = blockIdx.y, s = blockIdx.z;
  int32_t const n0 = warp * 8, k0 = grp * kGroupK, k1 = min(k0 + kGroupK, 2 * kD);
  __shared__ alignas(16) bf16_t s_x[MT * 16][KS];
  bf16_t const* A = cat + (static_cast<int64_t>(s) * C + m_base) * (2 * kD);
  bf16_t const* W = W_down + (static_cast<int64_t>(s) * kRank + n0 + g) * (2 * kD) + t * 16;
  float acc[MT][4] = {};
  for (int32_t k = k0; k < k1; k += KS) {
    __syncthreads();
#pragma unroll
    for (int32_t i = 0; i < MT * 16 * KS / 8 / 256; ++i) {
      int32_t const e = threadIdx.x + i * 256, r = e / (KS / 8), c = e % (KS / 8) * 8;
      if (m_base + r < C)
        *reinterpret_cast<uint4*>(&s_x[r][c]) =
            *reinterpret_cast<uint4 const*>(A + static_cast<int64_t>(r) * (2 * kD) + k + c);
    }
    u32x8 w[KS / 64];
#pragma unroll
    for (int32_t i = 0; i < KS / 64; ++i)
      w[i] = ld_w_v8(W + k + i * 64);
    __syncthreads();
#pragma unroll
    for (int32_t i = 0; i < KS / 64; ++i) {
#pragma unroll
      for (int32_t mt = 0; mt < MT; ++mt) {
        u32x8 x0, x1;
#pragma unroll
        for (int32_t j = 0; j < 2; ++j) {
          uint4 const a = *reinterpret_cast<uint4 const*>(&s_x[mt * 16 + g][i * 64 + t * 16 + j * 8]);
          uint4 const b = *reinterpret_cast<uint4 const*>(&s_x[mt * 16 + 8 + g][i * 64 + t * 16 + j * 8]);
          x0.v[4 * j] = a.x;
          x0.v[4 * j + 1] = a.y;
          x0.v[4 * j + 2] = a.z;
          x0.v[4 * j + 3] = a.w;
          x1.v[4 * j] = b.x;
          x1.v[4 * j + 1] = b.y;
          x1.v[4 * j + 2] = b.z;
          x1.v[4 * j + 3] = b.w;
        }
        mma_v8(acc[mt], x0, x1, w[i]);
      }
    }
  }
  float* P = partial + (static_cast<int64_t>(s) * kGroups + grp) * C * kRank;
#pragma unroll
  for (int32_t mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int32_t h = 0; h < 2; ++h) {
      int32_t const m = m_base + mt * 16 + h * 8 + g;
      if (m < C)
        *reinterpret_cast<float2*>(P + static_cast<int64_t>(m) * kRank + n0 + 2 * t) =
            make_float2(acc[mt][2 * h], acc[mt][2 * h + 1]);
    }
}

// grid (ceil(C / 64), kD / 64, NQ): controller up projections + mix from the BF16 sources.
template <bool ADD, int32_t N>
__global__ void __launch_bounds__(256, 3) loop_large_up_kernel(
    Src5 src,
    bf16_t const* addend,
    bf16_t const* prev0,
    bf16_t const* prev1,
    float const* w_dest,
    float const* w_msg,
    float const* partial,
    bf16_t const* W_gain,
    bf16_t const* W_forget,
    float* out,
    int32_t t0,
    int32_t C,
    int32_t ND) {
  constexpr int32_t MT = 4;
  int32_t const warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  int32_t const m_base = blockIdx.x * 16 * MT, s = blockIdx.z;
  int32_t const n0 = blockIdx.y * 64 + warp * 8, col = n0 + 2 * t;
  __shared__ alignas(16) bf16_t s_h[MT * 16][kRank];
  // hidden: FP32 group partials summed in order, then BF16.
  {
    float const* P = partial + static_cast<int64_t>(s) * kGroups * C * kRank;
    for (int32_t i = threadIdx.x; i < MT * 16 * (kRank / 4); i += 256) {
      int32_t const r = i / (kRank / 4), c = i % (kRank / 4) * 4;
      int32_t const m = m_base + r;
      if (m >= C) continue;
      float4 a = *reinterpret_cast<float4 const*>(P + static_cast<int64_t>(m) * kRank + c);
#pragma unroll
      for (int32_t gr = 1; gr < kGroups; ++gr) {
        float4 const b = *reinterpret_cast<float4 const*>(P + (static_cast<int64_t>(gr) * C + m) * kRank + c);
        a.x += b.x;
        a.y += b.y;
        a.z += b.z;
        a.w += b.w;
      }
      *reinterpret_cast<bf16x2_t*>(&s_h[r][c]) = __floats2bfloat162_rn(a.x, a.y);
      *reinterpret_cast<bf16x2_t*>(&s_h[r][c + 2]) = __floats2bfloat162_rn(a.z, a.w);
    }
  }
  int64_t const wr = (static_cast<int64_t>(s) * kD + n0 + g) * kRank + t * 16;
  u32x8 const wg = ld_w_v8(W_gain + wr), wf = ld_w_v8(W_forget + wr);
  __syncthreads();
  int32_t const qd = ND == 1 ? 0 : s;
#pragma unroll
  for (int32_t mt = 0; mt < MT; ++mt) {
    u32x8 x0, x1;
    int32_t const r0 = mt * 16 + g;
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
      uint2 const a = *reinterpret_cast<uint2 const*>(&s_h[r0][t * 16 + i * 4]);
      uint2 const b = *reinterpret_cast<uint2 const*>(&s_h[r0 + 8][t * 16 + i * 4]);
      x0.v[2 * i] = a.x;
      x0.v[2 * i + 1] = a.y;
      x1.v[2 * i] = b.x;
      x1.v[2 * i + 1] = b.y;
    }
    float ag[4] = {}, af[4] = {};
    mma_v8(ag, x0, x1, wg);
    mma_v8(af, x0, x1, wf);
#pragma unroll
    for (int32_t h = 0; h < 2; ++h) {
      int32_t const m = m_base + r0 + h * 8;
      if (m >= C) continue;
      int64_t const off = static_cast<int64_t>(t0 + m) * kD + col;
      float const* wd = w_dest + (static_cast<int64_t>(qd) * C + m) * 8;
      float const* wm = w_msg + (static_cast<int64_t>(s) * C + m) * 8;
      float d0 = 0.f, d1 = 0.f;
#pragma unroll
      for (int32_t n = 0; n < N; ++n) {
        float2 f = __bfloat1622float2(*reinterpret_cast<bf16x2_t const*>(src.p[n] + off));
        if constexpr (ADD) {
          if (n == N - 1) {
            float2 const a = __bfloat1622float2(*reinterpret_cast<bf16x2_t const*>(addend + off));
            f.x = __fadd_rn(f.x, a.x);
            f.y = __fadd_rn(f.y, a.y);
          }
        }
        d0 = __fmaf_rn(wd[n], f.x, d0);
        d1 = __fmaf_rn(wd[n], f.y, d1);
      }
      d0 *= wd[N];
      d1 *= wd[N];
      float2 const p0 = __bfloat1622float2(*reinterpret_cast<bf16x2_t const*>(prev0 + off));
      float2 const p1 = __bfloat1622float2(*reinterpret_cast<bf16x2_t const*>(prev1 + off));
      float const g0 = __fmaf_rn(wm[1], p1.x, wm[0] * p0.x) * wm[2], g1 = __fmaf_rn(wm[1], p1.y, wm[0] * p0.y) * wm[2];
      float const o0 = __fadd_rn(__fmul_rn(__fsub_rn(1.0f, tanhf(af[2 * h])), d0), __fmul_rn(tanhf(ag[2 * h]), g0));
      float const o1 =
          __fadd_rn(__fmul_rn(__fsub_rn(1.0f, tanhf(af[2 * h + 1])), d1), __fmul_rn(tanhf(ag[2 * h + 1]), g1));
      *reinterpret_cast<float2*>(out + (static_cast<int64_t>(s) * C + m) * kD + col) = make_float2(o0, o1);
    }
  }
}

__global__ void __launch_bounds__(256, 4) loop_large_norm_kernel(
    float const* in,
    bf16_t const* norm_w,
    bf16_t* out,
    int64_t out_stride,
    int32_t norm_stride,
    int32_t t0,
    int32_t C,
    float eps) {
  int32_t const t = blockIdx.x, s = blockIdx.y, tid = threadIdx.x;
  float const* src = in + (static_cast<int64_t>(s) * C + t) * kD;
  float x[kElems];
#pragma unroll
  for (int32_t i = 0; i < kElems; ++i)
    x[i] = src[tid + i * kBlock];
  __shared__ float s_r8[kWarps];
  float const rstd = compute_rstd_nofma(x, eps, s_r8);
  bf16_t* dst = out + s * out_stride + static_cast<int64_t>(t0 + t) * kD;
  bf16_t const* nw = norm_w + static_cast<int64_t>(s) * norm_stride;
#pragma unroll
  for (int32_t i = 0; i < kElems; ++i) {
    int32_t const d = tid + i * kBlock;
    dst[d] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(x[i], rstd), __bfloat162float(__ldg(&nw[d]))));
  }
}

// blocks+partial: 2..5 sources. scratch holds the chunk intermediates.
inline void loop_large_ctrl_rmsnorm(
    tvm::ffi::Optional<tvm::ffi::TensorView> b0,
    tvm::ffi::Optional<tvm::ffi::TensorView> b1,
    tvm::ffi::Optional<tvm::ffi::TensorView> b2,
    tvm::ffi::Optional<tvm::ffi::TensorView> b3,
    tvm::ffi::TensorView partial,
    tvm::ffi::Optional<tvm::ffi::TensorView> addend,
    tvm::ffi::TensorView dest_q,
    tvm::ffi::TensorView prev0,
    tvm::ffi::TensorView prev1,
    tvm::ffi::TensorView cross_q,
    tvm::ffi::TensorView down,
    tvm::ffi::TensorView gain,
    tvm::ffi::TensorView forget,
    tvm::ffi::TensorView norm_w,
    tvm::ffi::TensorView scratch,
    tvm::ffi::TensorView out,
    int64_t chunk,
    double eps,
    double norm_eps) {
  auto T = host::SymbolicSize{"tokens"};
  auto NQ = host::SymbolicSize{"streams"};
  auto ND = host::SymbolicSize{"dest_queries"};
  auto NN = host::SymbolicSize{"norms"};
  auto device = host::SymbolicDevice{};
  device.set_options<kDLCUDA>();
  host::TensorMatcher({T, kD})
      .with_dtype<bf16_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(partial)
      .verify(prev0)
      .verify(prev1);
  if (addend.has_value())
    host::TensorMatcher({T, kD}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(addend.value());
  host::TensorMatcher({ND, kD}).with_dtype<fp32_t>().with_device(device).ensure_alignment(16).verify(dest_q);
  host::TensorMatcher({NQ, kD}).with_dtype<fp32_t>().with_device(device).ensure_alignment(16).verify(cross_q);
  host::TensorMatcher({NQ, kRank, 2 * kD}).with_dtype<bf16_t>().with_device(device).ensure_alignment(32).verify(down);
  host::TensorMatcher({NQ, kD, kRank})
      .with_dtype<bf16_t>()
      .with_device(device)
      .ensure_alignment(32)
      .verify(gain)
      .verify(forget);
  host::TensorMatcher({NN, kD}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(norm_w);
  host::TensorMatcher({NQ, T, kD}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(out);
  tvm::ffi::Optional<tvm::ffi::TensorView> const blocks[4] = {b0, b1, b2, b3};
  Ptr4 sp{};
  int32_t const n_stack = verify_stack_blocks(blocks, 4, T, device, sp);
  CHECK_HOST(n_stack >= 1) << "loop_large: needs a finished block";
  Src5 src{};
  for (int32_t i = 0; i < n_stack; ++i)
    src.p[i] = sp.p[i];
  src.p[n_stack] = static_cast<bf16_t const*>(partial.data_ptr());
  int64_t const tokens = T.unwrap(), nq = NQ.unwrap(), nd = ND.unwrap(), nn = NN.unwrap();
  CHECK_HOST(nq >= 1 && nq <= 3 && (nd == 1 || nd == nq) && (nn == 1 || nn == nq)) << "loop_large: stream mismatch";
  CHECK_HOST(chunk > 0 && chunk % 32 == 0) << "loop_large: chunk must be a multiple of 32";
  int64_t const need = nq * chunk * (4 * kD + 4 * kGroups * kRank + 4 * kD + 64);
  CHECK_HOST(
      host::is_type<uint8_t>(scratch.dtype()) && scratch.numel() >= need &&
      reinterpret_cast<uintptr_t>(scratch.data_ptr()) % 256 == 0)
      << "loop_large: scratch needs " << need << " bytes";
  char* s = static_cast<char*>(scratch.data_ptr());
  auto* cat = reinterpret_cast<bf16_t*>(s);
  auto* fo = reinterpret_cast<float*>(s + nq * chunk * 4 * kD);
  auto* pt = reinterpret_cast<float*>(s + nq * chunk * 8 * kD);
  auto* wd = pt + nq * chunk * kGroups * kRank;
  auto* wm = wd + nq * chunk * 8;
  bf16_t const* add = addend.has_value() ? static_cast<bf16_t const*>(addend.value().data_ptr()) : nullptr;
  auto const dev = device.unwrap();
  auto run = [&](auto mix, auto up) {
    for (int64_t t0 = 0; t0 < tokens; t0 += chunk) {
      int32_t const C = static_cast<int32_t>(std::min<int64_t>(chunk, tokens - t0)), t = static_cast<int32_t>(t0);
      host::LaunchKernel(dim3(C, nq + nd, 1), 256, dev)(
          mix,
          src,
          add,
          static_cast<float const*>(dest_q.data_ptr()),
          static_cast<bf16_t const*>(prev0.data_ptr()),
          static_cast<bf16_t const*>(prev1.data_ptr()),
          static_cast<float const*>(cross_q.data_ptr()),
          cat,
          wd,
          wm,
          t,
          C,
          static_cast<int32_t>(nq),
          static_cast<int32_t>(nd),
          static_cast<float>(eps));
      host::LaunchKernel(dim3((C + 63) / 64, kGroups, nq), 256, dev)(
          loop_large_down_kernel, static_cast<bf16_t const*>(cat), static_cast<bf16_t const*>(down.data_ptr()), pt, C);
      host::LaunchKernel(dim3((C + 63) / 64, kD / 64, nq), 256, dev)(
          up,
          src,
          add,
          static_cast<bf16_t const*>(prev0.data_ptr()),
          static_cast<bf16_t const*>(prev1.data_ptr()),
          static_cast<float const*>(wd),
          static_cast<float const*>(wm),
          static_cast<float const*>(pt),
          static_cast<bf16_t const*>(gain.data_ptr()),
          static_cast<bf16_t const*>(forget.data_ptr()),
          fo,
          t,
          C,
          static_cast<int32_t>(nd));
      host::LaunchKernel(dim3(C, nq, 1), 256, dev)(
          loop_large_norm_kernel,
          static_cast<float const*>(fo),
          static_cast<bf16_t const*>(norm_w.data_ptr()),
          static_cast<bf16_t*>(out.data_ptr()),
          tokens * kD,
          static_cast<int32_t>(nn == 1 ? 0 : kD),
          t,
          C,
          static_cast<float>(norm_eps));
    }
  };
#define SGL_LL(A, N) run(loop_large_mix_kernel<A, N>, loop_large_up_kernel<A, N>)
  if (add) {
    if (n_stack == 1)
      SGL_LL(true, 2);
    else if (n_stack == 2)
      SGL_LL(true, 3);
    else if (n_stack == 3)
      SGL_LL(true, 4);
    else
      SGL_LL(true, 5);
  } else {
    if (n_stack == 1)
      SGL_LL(false, 2);
    else if (n_stack == 2)
      SGL_LL(false, 3);
    else if (n_stack == 3)
      SGL_LL(false, 4);
    else
      SGL_LL(false, 5);
  }
#undef SGL_LL
}
}  // namespace sglang::inkling2_norm_ctrl_sm120
