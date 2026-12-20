// Snapshot-free GDP (Gated DeltaProduct) MTP verify and one-launch replay commit on SM90, at Mistral 5 Flash's
// per-rank shape: 10 heads, K 128, V 64, 3 Householder sub-steps, 4 draft tokens, bf16 activations, fp32 state.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

namespace gdp_verify_replay {

constexpr int NH = 10;   // heads per rank
constexpr int KD = 128;  // key dim
constexpr int VD = 64;   // value dim
constexpr int TT = 4;    // draft tokens per row
constexpr int NI = 12;   // sub-steps per row: TT x 3 Householder
constexpr unsigned FULL = 0xffffffffu;
constexpr int kThreads = 256;

SGL_DEVICE float bf2f(uint16_t x) {
  return __uint_as_float(((unsigned)x) << 16);
}
SGL_DEVICE uint16_t f2bf(float f) {
  unsigned u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}
SGL_DEVICE void unpack4(uint2 r, float* o) {
  o[0] = __uint_as_float(r.x << 16);
  o[1] = __uint_as_float(r.x & 0xffff0000u);
  o[2] = __uint_as_float(r.y << 16);
  o[3] = __uint_as_float(r.y & 0xffff0000u);
}

// ---------------------------------------------------------------------------------------------------------------
// Verify. CTA = (head, row), 8 warps. Warp w: m-tile (w & 3) = V rows 16(w&3)..+15, K half (w >> 2). Column map of
// one 16-column chunk c0..c0+15 onto two m16n8k8 k-steps: lane (g, t) holds columns c0+4t..c0+4t+3; step A uses
// (c0+4t, c0+4t+1) as mma columns (t, t+4), step B (c0+4t+2, c0+4t+3). A and B operands use the same map.
SGL_DEVICE unsigned tf32(float x) {
  unsigned r;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
  return r;
}
SGL_DEVICE void mma8(float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// bf16 x4 (8 bytes) -> 4 tf32 operands (bf16 is exact in tf32)
SGL_DEVICE void bf4_tf32(uint2 r, unsigned* o) {
  o[0] = r.x << 16;
  o[1] = r.x & 0xffff0000u;
  o[2] = r.y << 16;
  o[3] = r.y & 0xffff0000u;
}
SGL_DEVICE const uint16_t* wrow(const uint16_t* q, const uint16_t* k, int bb, int h, int vec) {
  return vec < 12 ? k + ((size_t)(bb * NI + vec) * NH + h) * KD : q + ((size_t)(bb * TT + vec - 12) * NH + h) * KD;
}

__global__ void __launch_bounds__(kThreads, 3) gdp_verify(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ a,
    const uint16_t* __restrict__ b,
    const uint16_t* __restrict__ z,
    int64_t z_stride,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const uint16_t* __restrict__ nw,
    double eps_d,
    const float* __restrict__ pool,
    const int32_t* __restrict__ slots,
    uint16_t* __restrict__ out,
    double* __restrict__ ws_d,
    uint16_t* __restrict__ ws_k,
    double* __restrict__ ws_alpha) {
  const int h = blockIdx.x, bb = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t4 = lane & 3;
  const int mt = warp & 3, ks = warp >> 2;
  const int ra = mt * 16 + g, rb = ra + 8;

  __shared__ float sPP[2][VD][17];
  __shared__ float sGF[16][17];
  __shared__ double sInv[16], sBeta[12];
  __shared__ float sInvF[16], sBetaF[12], sAlphaF[4];
  __shared__ __align__(16) float sV[12][VD];
  __shared__ __align__(16) float sZ[4][VD];
  __shared__ float sRed[4][8];
  __shared__ __align__(16) double sD[VD * NI];

  // ---- prologue: the live slot and its state rows (the pool and the slot list are not written by the verify) ----
  const int slot = slots[bb];
  if (slot < 0) return;  // padding row: outputs are not read
  const float* S = pool + ((size_t)slot * NH + h) * (VD * KD);
  float4 fa[4], fb[4];
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const int col = (ks * 4 + cc) * 16 + 4 * t4;
    fa[cc] = __ldg(reinterpret_cast<const float4*>(S + ra * KD + col));
    fb[cc] = __ldg(reinterpret_cast<const float4*>(S + rb * KD + col));
  }
  // ---- B fragments (vectors g and 8+g, this warp's K half) straight from global ----
  uint2 wb0[4], wb1[4];
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const int col = (ks * 4 + cc) * 16 + 4 * t4;
    wb0[cc] = __ldg(reinterpret_cast<const uint2*>(wrow(q, k, bb, h, g) + col));
    wb1[cc] = __ldg(reinterpret_cast<const uint2*>(wrow(q, k, bb, h, 8 + g) + col));
  }
  // ---- per-row inputs of the recurrence / norm (16 rows of 64 bf16: 12 v, 4 z; 8 per thread), gates (fp64) ----
  if (tid < 128) {
    const int i = tid >> 3, c8 = (tid & 7) * 8;
    const uint16_t* src = i < 12 ? v + ((size_t)(bb * NI + i) * NH + h) * VD + c8
                                 : z + (size_t)(bb * TT + i - 12) * z_stride + h * VD + c8;
    const uint4 rr = __ldg(reinterpret_cast<const uint4*>(src));
    float f[8];
    unpack4(make_uint2(rr.x, rr.y), f);
    unpack4(make_uint2(rr.z, rr.w), f + 4);
    float* dst = i < 12 ? &sV[i][c8] : &sZ[i - 12][c8];
    *reinterpret_cast<float4*>(dst) = make_float4(f[0], f[1], f[2], f[3]);
    *reinterpret_cast<float4*>(dst + 4) = make_float4(f[4], f[5], f[6], f[7]);
  } else if (warp == 6) {
    if (lane < 12) {
      const double bv = (double)bf2f(b[(bb * NI + lane) * NH + h]);
      const double be = 1.0 / (1.0 + exp(-bv));
      sBeta[lane] = be;
      sBetaF[lane] = (float)be;
    } else if (lane < 16) {
      const int t = lane - 12;
      const double x = (double)bf2f(a[(bb * TT + t) * NH + h]) + (double)dt_bias[h];
      const double sp = x > 20.0 ? x : log1p(exp(x));
      const double al = exp(-exp((double)A_log[h]) * sp);
      sAlphaF[t] = (float)al;
      ws_alpha[(bb * NH + h) * 4 + t] = al;
    }
  }
  // ---- P = S0 . W^T on tf32 tensor cores (S0 split hi + lo, fp32 accumulation) ----
  {
    float p0[4] = {0.f, 0.f, 0.f, 0.f}, p1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
      const float xa[4] = {fa[cc].x, fa[cc].y, fa[cc].z, fa[cc].w};
      const float xb[4] = {fb[cc].x, fb[cc].y, fb[cc].z, fb[cc].w};
      unsigned ha[4], la[4], hb[4], lb[4], u0[4], u1[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        ha[e] = tf32(xa[e]);
        la[e] = tf32(xa[e] - __uint_as_float(ha[e]));
        hb[e] = tf32(xb[e]);
        lb[e] = tf32(xb[e] - __uint_as_float(hb[e]));
      }
      bf4_tf32(wb0[cc], u0);
      bf4_tf32(wb1[cc], u1);
      mma8(p0, la[0], lb[0], la[1], lb[1], u0[0], u0[1]);
      mma8(p1, la[0], lb[0], la[1], lb[1], u1[0], u1[1]);
      mma8(p0, la[2], lb[2], la[3], lb[3], u0[2], u0[3]);
      mma8(p1, la[2], lb[2], la[3], lb[3], u1[2], u1[3]);
      mma8(p0, ha[0], hb[0], ha[1], hb[1], u0[0], u0[1]);
      mma8(p1, ha[0], hb[0], ha[1], hb[1], u1[0], u1[1]);
      mma8(p0, ha[2], hb[2], ha[3], hb[3], u0[2], u0[3]);
      mma8(p1, ha[2], hb[2], ha[3], hb[3], u1[2], u1[3]);
    }
    sPP[ks][ra][2 * t4] = p0[0];
    sPP[ks][ra][2 * t4 + 1] = p0[1];
    sPP[ks][ra][8 + 2 * t4] = p1[0];
    sPP[ks][ra][9 + 2 * t4] = p1[1];
    sPP[ks][rb][2 * t4] = p0[2];
    sPP[ks][rb][2 * t4 + 1] = p0[3];
    sPP[ks][rb][8 + 2 * t4] = p1[2];
    sPP[ks][rb][9 + 2 * t4] = p1[3];
  }
  // ---- Gram = W . W^T (warp 7, all 128 columns; tf32 tensor cores, fp32 accumulation of exact bf16 products),
  //      inverse norms (fp64), raw k -> workspace ----
  if (warp == 7) {
    float g0[4] = {0.f, 0.f, 0.f, 0.f}, g1[4] = {0.f, 0.f, 0.f, 0.f};
    double n0 = 0.0, n1 = 0.0;
    const uint16_t* w0p = wrow(q, k, bb, h, g);
    const uint16_t* w1p = wrow(q, k, bb, h, 8 + g);
    uint16_t* k0p = ws_k + ((size_t)(bb * NH + h) * NI + g) * KD;
    uint16_t* k1p = ws_k + ((size_t)(bb * NH + h) * NI + 8 + g) * KD;
#pragma unroll
    for (int cc = 0; cc < 8; ++cc) {
      const int col = cc * 16 + 4 * t4;
      const uint2 r0 = cc >= 4 ? wb0[cc - 4] : __ldg(reinterpret_cast<const uint2*>(w0p + col));
      const uint2 r1 = cc >= 4 ? wb1[cc - 4] : __ldg(reinterpret_cast<const uint2*>(w1p + col));
      *reinterpret_cast<uint2*>(k0p + col) = r0;
      if (g < 4) *reinterpret_cast<uint2*>(k1p + col) = r1;
      unsigned u0[4], u1[4];
      bf4_tf32(r0, u0);
      bf4_tf32(r1, u1);
      mma8(g0, u0[0], u1[0], u0[1], u1[1], u0[0], u0[1]);
      mma8(g1, u0[0], u1[0], u0[1], u1[1], u1[0], u1[1]);
      mma8(g0, u0[2], u1[2], u0[3], u1[3], u0[2], u0[3]);
      mma8(g1, u0[2], u1[2], u0[3], u1[3], u1[2], u1[3]);
      // exact squared norms: bf16 squares are exact in fp32, summed in fp64
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float x0 = __uint_as_float(u0[e]), x1 = __uint_as_float(u1[e]);
        n0 += (double)(x0 * x0);
        n1 += (double)(x1 * x1);
      }
    }
    sGF[g][2 * t4] = g0[0];
    sGF[g][2 * t4 + 1] = g0[1];
    sGF[g + 8][2 * t4] = g0[2];
    sGF[g + 8][2 * t4 + 1] = g0[3];
    sGF[g][8 + 2 * t4] = g1[0];
    sGF[g][9 + 2 * t4] = g1[1];
    sGF[g + 8][8 + 2 * t4] = g1[2];
    sGF[g + 8][9 + 2 * t4] = g1[3];
    n0 += __shfl_xor_sync(FULL, n0, 1);
    n0 += __shfl_xor_sync(FULL, n0, 2);
    n1 += __shfl_xor_sync(FULL, n1, 1);
    n1 += __shfl_xor_sync(FULL, n1, 2);
    if (t4 == 0) {
      const double i0 = 1.0 / sqrt(n0 + 1e-6), i1 = 1.0 / sqrt(n1 + 1e-6);
      sInv[g] = i0;
      sInvF[g] = (float)i0;
      sInv[g + 8] = i1;
      sInvF[g + 8] = (float)i1;
    }
  }
  __syncthreads();
  // ---- row recurrence, 4 threads per V row (r = tid >> 2, s = tid & 3); d' -> workspace; gated RMSNorm epilogue ----
  {
    const int r = tid >> 2, s = tid & 3;
    const float* gp = &sGF[s][0];  // gp[17 * 4m + i] = G[4m + s][i]
    float acc[4], o = 0.0f;
    float aiv[3];  // this thread's own projections u_i / inv_i (i = 4j + s), for d' in fp64 after the chain
#pragma unroll
    for (int m = 0; m < 4; ++m)
      acc[m] = sPP[0][r][4 * m + s] + sPP[1][r][4 * m + s];
    // Recurrence of one V row on its 16 raw projections acc_j = S . w_j (w = 12 raw k, 4 raw q), in fp32: thread s owns
    // acc_j for j = s, s+4, s+8, s+12. Sub-step i: u = inv_i acc_i (from its owner by shfl), d = beta_i (v_i - u);
    // S <- S + d kn_i^T  <=>  acc_j += (d inv_i) G_ji for every j (consumed projections, and q projections of earlier
    // tokens, are dead, so no masking is needed). The decay multiplies every projection.
#pragma unroll
    for (int t = 0; t < TT; ++t) {
      {
        const float al = sAlphaF[t];
        acc[0] *= al;
        acc[1] *= al;
        acc[2] *= al;
        acc[3] *= al;
      }
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        const int i = 3 * t + j;
        const float ai = __shfl_sync(FULL, acc[i >> 2], (lane & ~3) | (i & 3));
        const float di = (sBetaF[i] * (sV[i][r] - ai * sInvF[i])) * sInvF[i];
        if (s == (i & 3)) aiv[i >> 2] = ai;
        acc[0] = fmaf(di, gp[i], acc[0]);
        acc[1] = fmaf(di, gp[4 * 17 + i], acc[1]);
        acc[2] = fmaf(di, gp[8 * 17 + i], acc[2]);
        acc[3] = fmaf(di, gp[12 * 17 + i], acc[3]);
      }
      if (s == t) o = (acc[3] * sInvF[12 + t]) * 0.08838834764831845f;
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) {  // d'_i = beta_i (v_i - inv_i acc_i) inv_i in fp64 (feeds the fp64 commit)
      const int i = 4 * j + s;
      sD[r * NI + i] = (sBeta[i] * ((double)sV[i][r] - (double)aiv[j] * sInv[i])) * sInv[i];
    }
    // token s: x = o_s * silu(z_s); output path only (bf16), so fast intrinsics are fine here
    const float zt = sZ[s][r];
    const float xg = o * __fdividef(zt, 1.0f + __expf(-zt));
    float sq = xg * xg;
    sq += __shfl_xor_sync(FULL, sq, 4);
    sq += __shfl_xor_sync(FULL, sq, 8);
    sq += __shfl_xor_sync(FULL, sq, 16);
    if (lane < 4) sRed[lane][warp] = sq;
    __syncthreads();
    {
      const double2* src = reinterpret_cast<const double2*>(sD);
      double2* dst = reinterpret_cast<double2*>(ws_d + (size_t)(bb * NH + h) * (VD * NI));
      for (int idx = tid; idx < VD * NI / 2; idx += kThreads)
        dst[idx] = src[idx];
    }
    float tot = sRed[s][0];
#pragma unroll
    for (int w = 1; w < 8; ++w)
      tot += sRed[s][w];
    const float rstd = rsqrtf(tot * (1.0f / 64.0f) + (float)eps_d);
    out[(size_t)(bb * TT + s) * (NH * VD) + h * VD + r] = f2bf(xg * rstd * bf2f(nw[h * VD + r]));
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Commit. grid (H, B, L), 256 threads. State after token n (the sequential update unrolled):
//   S_n = G_n S0 + D_n K,   G_n = prod_{t<=n} alpha_t,   D_n[r][i] = c_{n,i} d'_i[r],
//   c_{n,i} = prod_{tok(i)<t<=n} alpha_t (0 for i>=3(n+1))
// D_n K ([64 x 12] . [12 x 128]) runs on fp64 tensor cores (mma m8n8k4 f64) with the accumulator initialised to
// G_n S0: the update accumulates in fp64 and is rounded once to fp32, but d' comes from the verify's fp32 projection
// chain, so the state is accurate to fp32 level, not fp64. Warp w owns V rows 8w..8w+7; tile j covers columns
// 8j..8j+7. ws_d [L, Bmax, H, 64, 12] fp64 (d'_i = d_i inv_i), ws_k [L, Bmax, H, 12, 128] bf16,
// ws_alpha [L, Bmax, H, 4] fp64.
constexpr int KS = 132;  // padded fp64 row of sK: conflict-free B-fragment loads
constexpr int CH = 8;
SGL_DEVICE void dmma(double (&d)[2], double a, double b) {
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1}, {%2}, {%3}, {%0,%1};"
               : "+d"(d[0]), "+d"(d[1])
               : "d"(a), "d"(b));
}
SGL_DEVICE void apply_state(
    const float2 (&s0)[CH],
    int n,
    const double (&dv)[3],
    const double (&al)[4],
    const double (*sK)[KS],
    int c0,
    int g,
    int t,
    float* dst) {
  double gam = 1.0;
#pragma unroll
  for (int tt = 0; tt < 4; ++tt)
    if (tt <= n) gam *= al[tt];
  double av[3];
#pragma unroll
  for (int ks = 0; ks < 3; ++ks) {
    const int i = 4 * ks + t, tk = i / 3;
    double c = i < 3 * (n + 1) ? 1.0 : 0.0;
#pragma unroll
    for (int tt = 1; tt < 4; ++tt)
      if (tt > tk && tt <= n) c *= al[tt];
    av[ks] = c * dv[ks];
  }
  double d[CH][2];
#pragma unroll
  for (int j = 0; j < CH; ++j) {
    d[j][0] = gam * (double)s0[j].x;
    d[j][1] = gam * (double)s0[j].y;
  }
#pragma unroll
  for (int ks = 0; ks < 3; ++ks)
#pragma unroll
    for (int j = 0; j < CH; ++j)
      dmma(d[j], av[ks], sK[4 * ks + t][(c0 + j) * 8 + g]);
#pragma unroll
  for (int j = 0; j < CH; ++j)
    *reinterpret_cast<float2*>(dst + (c0 + j) * 8) = make_float2((float)d[j][0], (float)d[j][1]);
}

__global__ void __launch_bounds__(kThreads, 4) gdp_commit(
    float* __restrict__ pool,
    int64_t layer_stride,
    const int32_t* __restrict__ slots,
    const int32_t* __restrict__ accept,
    const int32_t* __restrict__ track_slots,
    const int32_t* __restrict__ track_steps,
    const double* __restrict__ ws_d,
    const uint16_t* __restrict__ ws_k,
    const double* __restrict__ ws_alpha,
    int bmax) {
  const int h = blockIdx.x, bb = blockIdx.y, l = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int slot = slots[bb];
  if (slot < 0) return;
  int acc = accept[bb];
  // accept < 0 leaves the live slot as it is, like the snapshot scatter (step < 0: no write).
  const bool do_live = acc >= 0;
  acc = acc > 3 ? 3 : acc;
  const int tsl = track_slots[bb], tst = track_steps[bb];
  const bool do_t = (tst >= 0) && (tsl >= 0);
  if (!do_live && !do_t) return;
  const int tsc = do_t ? (tst > 3 ? 3 : tst) : -1;

  const size_t lbh = ((size_t)l * bmax + bb) * NH + h;
  __shared__ __align__(16) double sK[NI][KS];
  for (int idx = tid; idx < NI * 32; idx += kThreads) {
    const int i = idx >> 5, c4 = idx & 31;
    float f[4];
    unpack4(reinterpret_cast<const uint2*>(ws_k + (lbh * NI + i) * KD)[c4], f);
    *reinterpret_cast<double2*>(&sK[i][c4 * 4]) = make_double2((double)f[0], (double)f[1]);
    *reinterpret_cast<double2*>(&sK[i][c4 * 4 + 2]) = make_double2((double)f[2], (double)f[3]);
  }
  double dv[3], al[4];
  const double* dp = ws_d + lbh * (VD * NI) + (warp * 8 + g) * NI + t;
#pragma unroll
  for (int ks = 0; ks < 3; ++ks)
    dv[ks] = dp[4 * ks];
#pragma unroll
  for (int tt = 0; tt < 4; ++tt)
    al[tt] = ws_alpha[lbh * 4 + tt];
  __syncthreads();
  const size_t roff = (size_t)(warp * 8 + g) * KD + 2 * t;
  float* lp = pool + (size_t)l * layer_stride + ((size_t)slot * NH + h) * (VD * KD) + roff;
  float* tp = pool + (size_t)l * layer_stride + ((size_t)(do_t ? tsl : slot) * NH + h) * (VD * KD) + roff;
#pragma unroll 1
  for (int c0 = 0; c0 < 16; c0 += CH) {
    float2 s0[CH];
#pragma unroll
    for (int j = 0; j < CH; ++j)
      s0[j] = *reinterpret_cast<const float2*>(lp + (c0 + j) * 8);
    if (do_t) apply_state(s0, tsc, dv, al, sK, c0, g, t, tp);
    if (do_live) apply_state(s0, acc, dv, al, sK, c0, g, t, lp);
  }
}

}  // namespace gdp_verify_replay

/// \brief Host launchers of the GDP verify and commit kernels.
struct GdpVerifyReplay {
  /**
   * \brief Verify of 4 chained draft tokens per row for one layer, gated RMSNorm fused.
   * \param q           bf16 [B*4, 10, 128]
   * \param k           bf16 [B*4, 3, 10, 128]
   * \param v           bf16 [B*4, 3, 10, 64]
   * \param a           bf16 [B*4, 10]
   * \param b           bf16 [B*4, 30]
   * \param z           bf16 [B*4, 640], unit last stride
   * \param A_log       fp32 [10]
   * \param dt_bias     fp32 [10]
   * \param norm_weight bf16 [640]
   * \param eps         RMSNorm epsilon
   * \param pool        fp32 [slots, 10, 64, 128], this layer's live state; read only
   * \param slots       int32 [B], < 0 for padding rows (skipped, outputs not written)
   * \param out         bf16 [B*4, 640]
   * \param ws_d        fp64 [Bmax, 10, 64, 12], this layer's records
   * \param ws_k        bf16 [Bmax, 10, 12, 128]
   * \param ws_alpha    fp64 [Bmax, 10, 4]
   */
  static void verify(
      tvm::ffi::TensorView q,
      tvm::ffi::TensorView k,
      tvm::ffi::TensorView v,
      tvm::ffi::TensorView a,
      tvm::ffi::TensorView b,
      tvm::ffi::TensorView z,
      tvm::ffi::TensorView A_log,
      tvm::ffi::TensorView dt_bias,
      tvm::ffi::TensorView norm_weight,
      double eps,
      tvm::ffi::TensorView pool,
      tvm::ffi::TensorView slots,
      tvm::ffi::TensorView out,
      tvm::ffi::TensorView ws_d,
      tvm::ffi::TensorView ws_k,
      tvm::ffi::TensorView ws_alpha) {
    using namespace host;
    using namespace gdp_verify_replay;
    auto B = SymbolicSize{"rows"};
    auto T = SymbolicSize{"tokens"};
    auto Bmax = SymbolicSize{"workspace_rows"};
    auto z_stride = SymbolicSize{"z_stride"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({B})  //
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(slots);
    TensorMatcher({T, NH, KD})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(q);
    TensorMatcher({T, 3, NH, KD})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(k);
    TensorMatcher({T, 3, NH, VD})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(v);
    TensorMatcher({T, NH})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(a);
    TensorMatcher({T, 3 * NH})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(b);
    TensorMatcher({T, NH * VD})  //
        .with_strides({z_stride, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(z);
    TensorMatcher({NH})  //
        .with_dtype<float>()
        .with_device(device)
        .verify(A_log)
        .verify(dt_bias);
    TensorMatcher({NH * VD})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(norm_weight);
    TensorMatcher({-1, NH, VD, KD})  //
        .with_dtype<float>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(pool);
    TensorMatcher({T, NH * VD})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(out);
    TensorMatcher({Bmax, NH, VD, NI})  //
        .with_dtype<double>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(ws_d);
    TensorMatcher({Bmax, NH, NI, KD})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(ws_k);
    TensorMatcher({Bmax, NH, TT})  //
        .with_dtype<double>()
        .with_device(device)
        .verify(ws_alpha);
    const int64_t rows = B.unwrap();
    CHECK_HOST(T.unwrap() == rows * TT) << "gdp verify: " << T.unwrap() << " tokens for " << rows << " rows";
    CHECK_HOST(rows <= Bmax.unwrap()) << "gdp verify: " << rows << " rows, workspace " << Bmax.unwrap();
    if (rows == 0) return;
    LaunchKernel(dim3(NH, static_cast<uint32_t>(rows)), kThreads, device.unwrap())(
        gdp_verify,
        static_cast<const uint16_t*>(q.data_ptr()),
        static_cast<const uint16_t*>(k.data_ptr()),
        static_cast<const uint16_t*>(v.data_ptr()),
        static_cast<const uint16_t*>(a.data_ptr()),
        static_cast<const uint16_t*>(b.data_ptr()),
        static_cast<const uint16_t*>(z.data_ptr()),
        z_stride.unwrap(),
        static_cast<const float*>(A_log.data_ptr()),
        static_cast<const float*>(dt_bias.data_ptr()),
        static_cast<const uint16_t*>(norm_weight.data_ptr()),
        eps,
        static_cast<const float*>(pool.data_ptr()),
        static_cast<const int32_t*>(slots.data_ptr()),
        static_cast<uint16_t*>(out.data_ptr()),
        static_cast<double*>(ws_d.data_ptr()),
        static_cast<uint16_t*>(ws_k.data_ptr()),
        static_cast<double*>(ws_alpha.data_ptr()));
  }

  /**
   * \brief For every layer l and row i: pool[l, slots[i]] = state after token accept[i] (0-based; accept < 0: no
   *        write), pool[l, track_slots[i]] = state after token track_steps[i] where both are >= 0. Reads each live
   *        slot's pre-verify state, so it must run exactly once per verify.
   * \param pool        fp32 [L, slots, 10, 64, 128], updated in place
   * \param slots       int32 [B], < 0 for padding rows
   * \param accept      int32 [B]
   * \param track_slots int32 [B]
   * \param track_steps int32 [B]
   * \param ws_d        fp64 [L, Bmax, 10, 64, 12]
   * \param ws_k        bf16 [L, Bmax, 10, 12, 128]
   * \param ws_alpha    fp64 [L, Bmax, 10, 4]
   */
  static void commit(
      tvm::ffi::TensorView pool,
      tvm::ffi::TensorView slots,
      tvm::ffi::TensorView accept,
      tvm::ffi::TensorView track_slots,
      tvm::ffi::TensorView track_steps,
      tvm::ffi::TensorView ws_d,
      tvm::ffi::TensorView ws_k,
      tvm::ffi::TensorView ws_alpha) {
    using namespace host;
    using namespace gdp_verify_replay;
    auto L = SymbolicSize{"layers"};
    auto B = SymbolicSize{"rows"};
    auto Bmax = SymbolicSize{"workspace_rows"};
    auto layer_stride = SymbolicSize{"layer_stride"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({L, -1, NH, VD, KD})  //
        .with_strides({layer_stride, NH * VD * KD, VD * KD, KD, 1})
        .with_dtype<float>()
        .with_device(device)
        .ensure_alignment(8)
        .verify(pool);
    TensorMatcher({B})  //
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(slots)
        .verify(accept)
        .verify(track_slots)
        .verify(track_steps);
    TensorMatcher({L, Bmax, NH, VD, NI})  //
        .with_dtype<double>()
        .with_device(device)
        .verify(ws_d);
    TensorMatcher({L, Bmax, NH, NI, KD})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(8)
        .verify(ws_k);
    TensorMatcher({L, Bmax, NH, TT})  //
        .with_dtype<double>()
        .with_device(device)
        .verify(ws_alpha);
    const int64_t rows = B.unwrap(), layers = L.unwrap();
    CHECK_HOST(rows <= Bmax.unwrap()) << "gdp commit: " << rows << " rows, workspace " << Bmax.unwrap();
    if (rows == 0 || layers == 0) return;
    LaunchKernel(dim3(NH, static_cast<uint32_t>(rows), static_cast<uint32_t>(layers)), kThreads, device.unwrap())(
        gdp_commit,
        static_cast<float*>(pool.data_ptr()),
        layer_stride.unwrap(),
        static_cast<const int32_t*>(slots.data_ptr()),
        static_cast<const int32_t*>(accept.data_ptr()),
        static_cast<const int32_t*>(track_slots.data_ptr()),
        static_cast<const int32_t*>(track_steps.data_ptr()),
        static_cast<const double*>(ws_d.data_ptr()),
        static_cast<const uint16_t*>(ws_k.data_ptr()),
        static_cast<const double*>(ws_alpha.data_ptr()),
        static_cast<int>(Bmax.unwrap()));
  }
};

}  // namespace sglang
