// H89 IQ: DSA indexer q path in one launch for M <= 16 tokens (GLM-5.3-Flash: 32 indexer heads x 128, q_lora 1536,
// hidden 4096; wq_b and weights_proj are replicated, so the kernel is TP-independent).
//   query[:, h*128:(h+1)*128] = q_lora @ Wqb[h*128:(h+1)*128]^T     (bf16 out, as the stock FlashInfer GEMV)
//   hw[:, h] = (x.float() @ Wg[h]^T) * hg_scale                     (fp32, as the stock fused head gate)
//   q_fp8, q_scale, wout = the stock indexer_qpath_fused op sequence on query (Hadamard, ue8m0 FP8 quant, gate product)
// Grid: 32 clusters of 4 CTAs (one cluster per head); CTA c of head h owns query rows h*128 + 32c .. +32 (full K, no
// split-K) and the head-gate K slice c*1024 .. +1024. Rows and gate partials go to the leader CTA's SMEM over DSMEM;
// after one cluster barrier the leader runs the q path for its head (warp per token).
// The weight slice (96 KB + 4 KB) is bulk-copied into SMEM BEFORE griddepcontrol.wait, so under PDL it streams while
// the predecessor (the q_a norm) runs.
// Numerics: the GEMV and head-gate sums are fp32 in a fixed order (accumulation order differs from FlashInfer's
// split-K / Triton's tree: Q2); the q path is the stock op sequence (bit-exact on a given query).
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>

namespace iq89 {
constexpr int K = 1536, KG = 4096, H = 32, D = 128, MAXM = 16;
constexpr int ROW = K * 2 + 16;                    // 3088 B padded smem row (ldmatrix rows on distinct banks)
constexpr int RPC = 32;                            // query rows per CTA
// H130 (SGLANG_OPT_DSA_INDEXER_FUSED_Q_PROJ_SMALL_M_ROWS): the SMEM layout is sized for MR token rows (16, or 8 when M <= 8: 146 KB instead of
// 182 KB, so the kernel fits beside a 74 KB FlashInfer split-K CTA on one SM). Only offsets move: same math, same bits.
template <int MR> struct Lay {
  static constexpr int SM_W = 0;                            // [32][ROW]
  static constexpr int SM_Q = SM_W + RPC * ROW;             // [MR][ROW] q_lora rows
  static constexpr int SM_ZERO = SM_Q + MR * ROW;           // 128 B zeros
  static constexpr int SM_WG = SM_ZERO + 128;               // [1024] fp32 head-gate weight slice
  static constexpr int SM_RED = SM_WG + 1024 * 4;           // [8 warps][16 x 16] fp32
  static constexpr int SM_HEAD = SM_RED + 8 * 256 * 4;      // leader: [MR][128] fp32 (bf16-rounded query of the head)
  static constexpr int SM_GP = SM_HEAD + MR * D * 4;        // leader: [4][MAXM] fp32 gate partials
  static constexpr int SM_GR = SM_GP + 4 * MAXM * 4;        // [8 warps][MAXM] fp32 block-reduce scratch
  static constexpr int SM_GQ = SM_GR + 8 * MAXM * 4;        // [MR][256] fp32 per-thread head-gate partials
  static constexpr int SM_BAR = SM_GQ + MR * 256 * 4;       // mbarrier (weights), +8: leader's gather mbarrier
  static constexpr int SMEM = SM_BAR + 64;
};

struct Params {
  const __nv_bfloat16* q; int ldq;      // [M, ldq] normed q_lora
  const __nv_bfloat16* x; int ldx;      // [M, ldx] indexer input (hidden)
  const __nv_bfloat16* wqb;             // [4096, 1536]
  const float* wg;                      // [32, 4096]
  const __nv_bfloat16* ext_query;       // optional [M, 4096]: run the q path on this query (test)
  __nv_bfloat16* query_out;             // optional [M, 4096] (test)
  float* hw_out;                        // optional [M, 32] (test)
  uint8_t* qfp8; float* qscale; float* wout;
  int M; float had_scale, softmax_scale, hg_scale; int round_scale; int pdl;
  long long* dbg;                       // optional [grid][8] globaltimer stamps (test)
  const __nv_bfloat16* qn_w; float qn_eps;  // optional: q is the RAW q_a; RMSNorm(q_a) * qn_w in-kernel
  __nv_bfloat16* qn_out;                // optional [M, 1536] normed q (test)
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint32_t bar, int cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(cnt)); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nW%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W%=;\n}\n" ::"r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ uint32_t mapa(uint32_t a, uint32_t rank) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
__device__ __forceinline__ void st_cluster_f32(uint32_t a, float v) { asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(a), "f"(v) : "memory"); }
__device__ __forceinline__ void st_async_f32(uint32_t a, float v, uint32_t rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" ::"r"(a), "f"(v), "r"(rbar) : "memory");
}
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ long long gtimer() { long long v; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v)); return v; }
#define STAMP(i) do { if (p.dbg && t == 0) p.dbg[blockIdx.x * 8 + (i)] = gtimer(); } while (0)
__device__ __forceinline__ float ex2_approx(float x) { float y; asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float div_full(float a, float b) { float y; asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y; }
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

template <int MR>
__global__ void __cluster_dims__(4, 1, 1) __launch_bounds__(256, 1) iq_kernel(const Params p) {
  constexpr int SM_W = Lay<MR>::SM_W, SM_Q = Lay<MR>::SM_Q, SM_ZERO = Lay<MR>::SM_ZERO, SM_WG = Lay<MR>::SM_WG;
  constexpr int SM_RED = Lay<MR>::SM_RED, SM_HEAD = Lay<MR>::SM_HEAD, SM_GP = Lay<MR>::SM_GP, SM_GQ = Lay<MR>::SM_GQ;
  constexpr int SM_BAR = Lay<MR>::SM_BAR;
  extern __shared__ __align__(128) uint8_t smem[];
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  const uint32_t c = cluster_rank();
  const int h = blockIdx.x >> 2;
  const int M = p.M;
  const uint32_t bar = smem_u32(smem + SM_BAR);
  STAMP(0);
  const uint32_t bar2 = bar + 8;
  if (t == 0) {
    mbar_init(bar, 1);
    if (c == 0) mbar_init(bar2, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    mbar_expect_tx(bar, RPC * K * 2 + 1024 * 4);
    const __nv_bfloat16* wrow = p.wqb + (size_t)(h * D + c * RPC) * K;
    for (int r = 0; r < RPC; ++r) bulk_g2s(smem_u32(smem + SM_W + r * ROW), wrow + (size_t)r * K, K * 2, bar);
    bulk_g2s(smem_u32(smem + SM_WG), p.wg + (size_t)h * KG + c * 1024, 1024 * 4, bar);
    if (c == 0) mbar_expect_tx(bar2, 3u * (uint32_t)(RPC * M * 4 + M * 4));
  }
  if (t < 8) reinterpret_cast<uint4*>(smem + SM_ZERO)[t] = make_uint4(0, 0, 0, 0);
  // cluster phase 0: every CTA of the cluster has started (DSMEM targets exist) before the first remote store
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  uint4 qw[6];
  if (p.qn_w) {
#pragma unroll
    for (int j = 0; j < 6; ++j) qw[j] = __ldg(reinterpret_cast<const uint4*>(p.qn_w) + lane + 32 * j);
  }
  if (p.pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
  STAMP(1);
  if (p.pdl) asm volatile("griddepcontrol.launch_dependents;");
  // q_lora rows -> smem
  constexpr int K8 = K / 8;
  for (int i = t; i < M * K8; i += 256) {
    const int m = i / K8, cc = i - m * K8;
    *reinterpret_cast<uint4*>(smem + SM_Q + m * ROW + cc * 16) =
        __ldcg(reinterpret_cast<const uint4*>(p.q + (size_t)m * p.ldq) + cc);
  }
  // head-gate x slice: thread t owns k = c*1024 + 4t .. +3
  uint2 xr[MAXM];
#pragma unroll
  for (int m = 0; m < MAXM; ++m)
    if (m < M) xr[m] = __ldcg(reinterpret_cast<const uint2*>(p.x + (size_t)m * p.ldx + c * 1024 + 4 * t));
  __syncthreads();
  if (p.qn_w) {
    // RMSNorm per token (warp per token): fp32 sum of squares, rsqrt.approx, bf16((x * rstd) * w)
    for (int m = warp; m < M; m += 8) {
      uint4 v[6];
      float ss = 0.f;
#pragma unroll
      for (int j = 0; j < 6; ++j) {
        v[j] = *reinterpret_cast<const uint4*>(smem + SM_Q + m * ROW + (lane + 32 * j) * 16);
        const __nv_bfloat16* e = reinterpret_cast<const __nv_bfloat16*>(&v[j]);
#pragma unroll
        for (int u = 0; u < 8; ++u) { const float f = __bfloat162float(e[u]); ss = fmaf(f, f, ss); }
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      float rstd;
      asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rstd) : "f"(ss / (float)K + p.qn_eps));
#pragma unroll
      for (int j = 0; j < 6; ++j) {
        __nv_bfloat16* e = reinterpret_cast<__nv_bfloat16*>(&v[j]);
        const __nv_bfloat16* w = reinterpret_cast<const __nv_bfloat16*>(&qw[j]);
#pragma unroll
        for (int u = 0; u < 8; ++u) e[u] = __float2bfloat16((__bfloat162float(e[u]) * rstd) * __bfloat162float(w[u]));
        *reinterpret_cast<uint4*>(smem + SM_Q + m * ROW + (lane + 32 * j) * 16) = v[j];
        if (p.qn_out && blockIdx.x == 0) reinterpret_cast<uint4*>(p.qn_out + (size_t)m * K)[lane + 32 * j] = v[j];
      }
    }
    __syncthreads();
  }
  STAMP(2);
  mbar_wait(bar, 0);
  STAMP(3);
  // ---- head gate partial (fp32 FMA, fixed order) ----
  {
    const float4 w4 = reinterpret_cast<const float4*>(smem + SM_WG)[t];
    float* gq = reinterpret_cast<float*>(smem + SM_GQ);
#pragma unroll
    for (int m = 0; m < MAXM; ++m) {
      if (m < M) {
        const __nv_bfloat16* e = reinterpret_cast<const __nv_bfloat16*>(&xr[m]);
        float s = __bfloat162float(e[0]) * w4.x;
        s = fmaf(__bfloat162float(e[1]), w4.y, s);
        s = fmaf(__bfloat162float(e[2]), w4.z, s);
        s = fmaf(__bfloat162float(e[3]), w4.w, s);
        gq[m * 256 + t] = s;
      }
    }
  }
  // ---- GEMV: 32 rows (2 tiles of 16) x M tokens, K split over 4 warps per tile ----
  {
    const int tile = warp & 1, part = warp >> 1;
    constexpr int NKS = (K / 16) / 4;  // 24 k-steps per warp
    const int ks0 = part * NKS;
    const uint32_t sA = smem_u32(smem + SM_W + tile * 16 * ROW), sB = smem_u32(smem + SM_Q), zero = smem_u32(smem + SM_ZERO);
    const int r8 = lane & 7, sel = lane >> 3;
    const uint32_t aBase = sA + (r8 + (sel & 1) * 8) * ROW + (sel >> 1) * 16;
    const int tok = r8 + (sel >> 1) * 8;
    const bool live = tok < M;
    const uint32_t bBase = sB + tok * ROW + (sel & 1) * 16;
    float ac[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 8; ++j) ac[i][j] = 0.f;
    const bool two = M > 8;
#pragma unroll
    for (int s0 = 0; s0 < NKS; s0 += 4) {
      uint32_t A[4][4], B[4][4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int kb = (ks0 + s0 + i) * 32;
        ldsm_x4(aBase + kb, A[i][0], A[i][1], A[i][2], A[i][3]);
        ldsm_x4(live ? bBase + kb : zero, B[i][0], B[i][1], B[i][2], B[i][3]);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        mma16816(ac[i], A[i][0], A[i][1], A[i][2], A[i][3], B[i][0], B[i][1]);
        if (two) mma16816(ac[i] + 4, A[i][0], A[i][1], A[i][2], A[i][3], B[i][2], B[i][3]);
      }
    }
    float* s = reinterpret_cast<float*>(smem + SM_RED) + warp * 256;
    const int g = lane >> 2, q = lane & 3;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      float v0 = ((ac[0][nt * 4 + 0] + ac[1][nt * 4 + 0]) + ac[2][nt * 4 + 0]) + ac[3][nt * 4 + 0];
      float v1 = ((ac[0][nt * 4 + 1] + ac[1][nt * 4 + 1]) + ac[2][nt * 4 + 1]) + ac[3][nt * 4 + 1];
      float v2 = ((ac[0][nt * 4 + 2] + ac[1][nt * 4 + 2]) + ac[2][nt * 4 + 2]) + ac[3][nt * 4 + 2];
      float v3 = ((ac[0][nt * 4 + 3] + ac[1][nt * 4 + 3]) + ac[2][nt * 4 + 3]) + ac[3][nt * 4 + 3];
      s[g * 16 + nt * 8 + q * 2] = v0;
      s[g * 16 + nt * 8 + q * 2 + 1] = v1;
      s[(g + 8) * 16 + nt * 8 + q * 2] = v2;
      s[(g + 8) * 16 + nt * 8 + q * 2 + 1] = v3;
    }
  }
  __syncthreads();
  STAMP(4);
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  // reduce: rows 32 x M tokens; bf16-rounded value -> leader's SM_HEAD[tok][c*32 + row] (st.async + leader mbarrier)
  {
    const float* red = reinterpret_cast<const float*>(smem + SM_RED);
    const uint32_t headL = smem_u32(smem + SM_HEAD), gpL = smem_u32(smem + SM_GP);
    const uint32_t headR = mapa(headL, 0), gpR = mapa(gpL, 0), barR = mapa(bar2, 0);
    for (int i = t; i < RPC * M; i += 256) {
      const int tk = i / RPC, rr = i - tk * RPC;
      const int tl = rr >> 4, f = rr & 15;
      float v = 0.f;
#pragma unroll
      for (int pp = 0; pp < 4; ++pp) v += red[(pp * 2 + tl) * 256 + f * 16 + tk];
      const float vb = __bfloat162float(__float2bfloat16(v));
      if (p.query_out) p.query_out[(size_t)tk * (H * D) + h * D + c * RPC + rr] = __float2bfloat16(v);
      const uint32_t off = (uint32_t)((tk * D + c * RPC + rr) * 4);
      if (c == 0) reinterpret_cast<float*>(smem + SM_HEAD)[tk * D + rr] = vb;
      else st_async_f32(headR + off, vb, barR);
    }
    // head-gate partial of this CTA's K slice: warp per token, fixed order (8 sequential, then butterfly)
    const float* gq = reinterpret_cast<const float*>(smem + SM_GQ);
    for (int m = warp; m < M; m += 8) {
      float sg = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) sg += gq[m * 256 + lane * 8 + j];
#pragma unroll
      for (int o = 16; o; o >>= 1) sg += __shfl_xor_sync(0xffffffffu, sg, o);
      if (lane == 0) {
        if (c == 0) reinterpret_cast<float*>(smem + SM_GP)[m] = sg;
        else st_async_f32(gpR + (uint32_t)((c * MAXM + m) * 4), sg, barR);
      }
    }
  }
  STAMP(5);
  if (c != 0) return;
  __syncthreads();
  mbar_wait(bar2, 0);
  // ---- leader: q path for head h, warp per token; lane holds elements 4*lane .. +3 ----
  float* head = reinterpret_cast<float*>(smem + SM_HEAD);
  const float* gp = reinterpret_cast<const float*>(smem + SM_GP);
  for (int r = warp; r < M; r += 8) {
    float x0, x1, x2, x3;
    if (p.ext_query) {
      const uint2 raw = __ldcg(reinterpret_cast<const uint2*>(p.ext_query + (size_t)r * (H * D) + h * D + 4 * lane));
      const __nv_bfloat16* e = reinterpret_cast<const __nv_bfloat16*>(&raw);
      x0 = __bfloat162float(e[0]); x1 = __bfloat162float(e[1]); x2 = __bfloat162float(e[2]); x3 = __bfloat162float(e[3]);
    } else {
      const float4 v = reinterpret_cast<const float4*>(head + r * D)[lane];
      x0 = v.x; x1 = v.y; x2 = v.z; x3 = v.w;
    }
    float a, b;
    a = x0 + x1; b = x0 - x1; x0 = a; x1 = b;
    a = x2 + x3; b = x2 - x3; x2 = a; x3 = b;
    a = x0 + x2; b = x0 - x2; x0 = a; x2 = b;
    a = x1 + x3; b = x1 - x3; x1 = a; x3 = b;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const bool hi = lane & o;
      const float y0 = __shfl_xor_sync(0xffffffffu, x0, o), y1 = __shfl_xor_sync(0xffffffffu, x1, o);
      const float y2 = __shfl_xor_sync(0xffffffffu, x2, o), y3 = __shfl_xor_sync(0xffffffffu, x3, o);
      x0 = hi ? y0 - x0 : x0 + y0;
      x1 = hi ? y1 - x1 : x1 + y1;
      x2 = hi ? y2 - x2 : x2 + y2;
      x3 = hi ? y3 - x3 : x3 + y3;
    }
    x0 = __bfloat162float(__float2bfloat16(x0 * p.had_scale));
    x1 = __bfloat162float(__float2bfloat16(x1 * p.had_scale));
    x2 = __bfloat162float(__float2bfloat16(x2 * p.had_scale));
    x3 = __bfloat162float(__float2bfloat16(x3 * p.had_scale));
    float amax = warp_max(fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3))));
    amax = fmaxf(amax, 1e-4f);
    const float inv448 = 1.0f / 448.0f;
    const float scale = p.round_scale ? ex2_approx(ceilf(log2f(amax * inv448))) : amax * inv448;
    const float y0 = fminf(fmaxf(div_full(x0, scale), -448.f), 448.f);
    const float y1 = fminf(fmaxf(div_full(x1, scale), -448.f), 448.f);
    const float y2 = fminf(fmaxf(div_full(x2, scale), -448.f), 448.f);
    const float y3 = fminf(fmaxf(div_full(x3, scale), -448.f), 448.f);
    const uint32_t packed = (uint32_t)__nv_cvt_float_to_fp8(y0, __NV_SATFINITE, __NV_E4M3) |
                            ((uint32_t)__nv_cvt_float_to_fp8(y1, __NV_SATFINITE, __NV_E4M3) << 8) |
                            ((uint32_t)__nv_cvt_float_to_fp8(y2, __NV_SATFINITE, __NV_E4M3) << 16) |
                            ((uint32_t)__nv_cvt_float_to_fp8(y3, __NV_SATFINITE, __NV_E4M3) << 24);
    reinterpret_cast<uint32_t*>(p.qfp8 + ((size_t)r * H + h) * D)[lane] = packed;
    if (lane == 0) {
      const float hw = (((gp[0 * MAXM + r] + gp[1 * MAXM + r]) + gp[2 * MAXM + r]) + gp[3 * MAXM + r]) * p.hg_scale;
      if (p.hw_out) p.hw_out[r * H + h] = hw;
      p.qscale[r * H + h] = scale;
      p.wout[r * H + h] = (hw * scale) * p.softmax_scale;
    }
  }
  if (p.dbg) { __syncthreads(); STAMP(6); }
}
}  // namespace iq89

void iq(torch::Tensor q, torch::Tensor x, torch::Tensor wqb, torch::Tensor wg, c10::optional<torch::Tensor> ext_query,
        c10::optional<torch::Tensor> query_out, c10::optional<torch::Tensor> hw_out, torch::Tensor qfp8, torch::Tensor qscale,
        torch::Tensor wout, double had_scale, double softmax_scale, double hg_scale, bool round_scale, bool pdl,
        c10::optional<torch::Tensor> dbg, c10::optional<torch::Tensor> qn_w, double qn_eps,
        c10::optional<torch::Tensor> qn_out, bool mr_small) {
  using namespace iq89;
  const int M = q.size(0);
  TORCH_CHECK(M >= 1 && M <= MAXM && q.size(1) == K && x.size(1) == KG && wqb.size(0) == H * D && wqb.size(1) == K);
  TORCH_CHECK(q.stride(1) == 1 && x.stride(1) == 1 && wqb.is_contiguous() && wg.is_contiguous() && wg.scalar_type() == at::kFloat);
  TORCH_CHECK((q.stride(0) * 2) % 16 == 0 && (x.stride(0) * 2) % 8 == 0);
  Params p;
  p.q = (const __nv_bfloat16*)q.data_ptr(); p.ldq = q.stride(0);
  p.x = (const __nv_bfloat16*)x.data_ptr(); p.ldx = x.stride(0);
  p.wqb = (const __nv_bfloat16*)wqb.data_ptr(); p.wg = (const float*)wg.data_ptr();
  p.ext_query = ext_query.has_value() ? (const __nv_bfloat16*)ext_query->data_ptr() : nullptr;
  p.query_out = query_out.has_value() ? (__nv_bfloat16*)query_out->data_ptr() : nullptr;
  p.hw_out = hw_out.has_value() ? (float*)hw_out->data_ptr() : nullptr;
  p.qfp8 = (uint8_t*)qfp8.data_ptr(); p.qscale = (float*)qscale.data_ptr(); p.wout = (float*)wout.data_ptr();
  p.M = M; p.had_scale = (float)had_scale; p.softmax_scale = (float)softmax_scale; p.hg_scale = (float)hg_scale;
  p.round_scale = round_scale ? 1 : 0; p.pdl = pdl ? 1 : 0;
  p.dbg = dbg.has_value() ? (long long*)dbg->data_ptr() : nullptr;
  p.qn_w = qn_w.has_value() ? (const __nv_bfloat16*)qn_w->data_ptr() : nullptr; p.qn_eps = (float)qn_eps;
  p.qn_out = qn_out.has_value() ? (__nv_bfloat16*)qn_out->data_ptr() : nullptr;
  if (p.qn_w) TORCH_CHECK(qn_w->numel() == K && qn_w->is_contiguous() && qn_w->scalar_type() == at::kBFloat16);
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(iq_kernel<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay<16>::SMEM);
    cudaFuncSetAttribute(iq_kernel<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, Lay<8>::SMEM);
    attr = true;
  }
  const bool mr8 = mr_small && M <= 8;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(H * 4); cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = mr8 ? Lay<8>::SMEM : Lay<16>::SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = at; cfg.numAttrs = 1;
  if (mr8) C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, iq_kernel<8>, p));
  else C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, iq_kernel<16>, p));
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("iq", &iq, py::arg("q"), py::arg("x"), py::arg("wqb"), py::arg("wg"), py::arg("ext_query"), py::arg("query_out"), py::arg("hw_out"), py::arg("qfp8"), py::arg("qscale"), py::arg("wout"), py::arg("had_scale"), py::arg("softmax_scale"), py::arg("hg_scale"), py::arg("round_scale"), py::arg("pdl"), py::arg("dbg") = py::none(), py::arg("qn_w") = py::none(), py::arg("qn_eps") = 1e-5, py::arg("qn_out") = py::none(), py::arg("mr_small") = false); }
