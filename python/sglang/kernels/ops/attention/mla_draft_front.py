# SPDX-License-Identifier: Apache-2.0
"""MLA attention front of a NextN draft layer at M = 1 (draft decode), in two PDL launches.

  FA (``front_a``): input_layernorm (RMSNorm 4096) folded into the fused q/kv_a GEMV [2048 x 4096] (BF16,
      replicated). 128 CTAs x 256 threads; CTA b owns rows [16 b, 16 b + 16), bulk-copied into SMEM before
      griddepcontrol.wait. After the wait every CTA reads the 4096-wide hidden, reduces its sum of squares itself and
      normalizes it in SMEM (bf16, as the stock norm writes it), then dots its rows (fp32) -> bf16 latent [2048].
  FB (``qprep``): q_a_layernorm (1536) + q_b (256 rows x K 1536 per head on this rank) + the absorbed w_kc bmm
      (per head [256] x [256 x 512]) + the BF16 -> E4M3 q cast, plus kv_a_layernorm (512) + the E4M3 KV write. One
      8-CTA cluster per head: rank r owns q_b rows r*32 .. +32 and w_kc columns r*64 .. +64, loaded before the PDL
      wait; q_nope is exchanged through DSMEM. The KV row runs in one more cluster (up to 8 heads) or in a 9th warp
      of cluster 0.

Numerics: fp32 accumulation in another order than the stock split-K GEMVs, bmm and norms (accumulation order
only); bf16 roundings at the stock points (normed hidden, latent, normed q/kv, q_nope, absorbed q); the E4M3 casts
replicate c10::Float8_e4m3fn (round-to-nearest-even, >= 480 -> NaN) bit for bit.

Built with NVRTC through sgl-nvidia-mega's builder (``sgl_nvidia_mega.common.jit``).
"""

from __future__ import annotations

import ctypes
import functools

import torch

HID, QA, KVA, DN = 4096, 1536, 512, 256

SOURCE = r"""typedef unsigned int u32; typedef unsigned long long u64; typedef unsigned short u16; typedef unsigned char u8;
#define HID 4096
#define QA 1536
#define KVA 512
#define DN 256
#define NT 256

struct PA {
  const u16* x; const u16* wn; const u16* w; u16* out; float eps; int donorm;  // donorm 0: x is already normed
};
struct PB {
  const u16* lat;      // [2048] bf16 latent from FA: q_a [0, 1536), kv [1536, 2048)
  const u16* wqn; const u16* wkvn;   // q_a_layernorm [1536], kv_a_layernorm [512]
  const u16* wqb;      // [NH*256, 1536] rows of this rank
  const u16* wkc;      // [NH][512 c][256 k] (c-major copy of w_kc)
  u8* qout;            // [NH * 512] e4m3
  u8* kv;              // KV pool base (e4m3)
  const long long* loc;  // out_cache_loc [1]
  u16* qnope_out;      // [NH*256] bf16 q_nope (handed on to the attention)
  u16* kvn_out;        // [512] bf16 normed kv (handed on to the attention)
  long long kv_stride; // bytes per token slot
  float eps_q; float eps_kv;
  int nh; int loc_i32;
};

static __device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float((h & 0xffffu) << 16); }
static __device__ __forceinline__ u32 f2bf(float f) { u16 h; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(f)); return (u32)h; }
static __device__ __forceinline__ u32 sa(const void* p) { u64 a; asm("cvta.to.shared.u64 %0, %1;" : "=l"(a) : "l"((u64)p)); return (u32)a; }
static __device__ __forceinline__ float dot2(u32 w, u32 x, float a) {
  a = fmaf(__uint_as_float(x << 16), __uint_as_float(w << 16), a);
  return fmaf(__uint_as_float(x & 0xffff0000u), __uint_as_float(w & 0xffff0000u), a);
}
static __device__ __forceinline__ float dot8(const uint4& w, const uint4& x, float a) {
  a = dot2(w.x, x.x, a); a = dot2(w.y, x.y, a); a = dot2(w.z, x.z, a); return dot2(w.w, x.w, a);
}
static __device__ __forceinline__ uint4 lds128(u32 a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v;
}
static __device__ __forceinline__ uint4 ldg_v4(const void* p) {
  uint4 v; asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory"); return v;
}
static __device__ __forceinline__ uint4 ldg_nc(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v;
}
static __device__ __forceinline__ uint4 ldv_v4(const u32* p) {
  uint4 v; asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory"); return v;
}
static __device__ __forceinline__ u32 ld_rlx32(const u32* p) { u32 v; asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
static __device__ __forceinline__ void st_rlx32(u32* p, u32 v) { asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
static __device__ __forceinline__ void mbar_init(u32 a, u32 n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(n) : "memory"); }
static __device__ __forceinline__ void mbar_expect(u32 a, u32 b) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(b) : "memory"); }
static __device__ __forceinline__ void mbar_wait(u32 a, u32 ph) {
  u32 ok = 0;
  while (!ok) {
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                 : "=r"(ok) : "r"(a), "r"(ph) : "memory");
  }
}
static __device__ __forceinline__ void bulk(u32 dst, const void* src, u32 bytes, u32 bar) {
  asm volatile("{ .reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0;"
               " cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], pol; }"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
static __device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
static __device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

// c10::detail::fp8e4m3fn_from_fp32_value, bit for bit
static __device__ __forceinline__ u32 f2e4m3(float f) {
  const u32 fp8_max = 1087u << 20;
  const u32 denorm_mask = 141u << 23;
  u32 fb = __float_as_uint(f);
  u32 result;
  const u32 sign = fb & 0x80000000u;
  fb ^= sign;
  if (fb >= fp8_max) {
    result = 0x7f;
  } else if (fb < (121u << 23)) {
    fb = __float_as_uint(__uint_as_float(fb) + __uint_as_float(denorm_mask));
    result = (fb - denorm_mask) & 0xff;
  } else {
    u32 mant_odd = (fb >> 20) & 1;
    fb += ((u32)(7 - 127) << 23) + 0x7FFFF;
    fb += mant_odd;
    result = (fb >> 20) & 0xff;
  }
  return result | (sign >> 24);
}

static __device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
// block-wide sum over NT threads; every thread gets the total (fixed order: warps 0..7)
static __device__ __forceinline__ float block_sum(float v, float* red) {
  v = warp_sum(v);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads();
  if (l == 0) red[w] = v;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int i = 0; i < NT / 32; ++i) t += red[i];
  return t;
}

// Stock rmsnorm_kernel order (sglang jit rmsnorm.cuh, decode schedule, bf16, Blackwell): TPR threads per row,
// VPT 32-byte vectors per thread at element (i*TPR + t)*16; acc0 over even, acc1 over odd elements (i outer, pair j
// inner, fma); xor-butterfly warp sum of acc0 + acc1; warps summed in order from 0; r = rsqrtf(sum * (1/D) + eps);
// out = bf16((x * w) * r). Threads t < TPR of the calling CTA play the stock threads; the result is bitwise.
template <int D, int TPR, int VPT>
static __device__ __forceinline__ float stock_rstd(const u32 (&xv)[VPT * 8], float eps, float* red) {
  const int t = threadIdx.x;
  float acc0 = 0.f, acc1 = 0.f;
  if (t < TPR) {
#pragma unroll
    for (int i = 0; i < VPT * 8; ++i) {
      const float e0 = bf2f(xv[i]), e1 = bf2f(xv[i] >> 16);
      acc0 = fmaf(e0, e0, acc0); acc1 = fmaf(e1, e1, acc1);
    }
  }
  float sm_ = warp_sum(acc0 + acc1);
  __syncthreads();
  if ((t & 31) == 0 && t < TPR) red[t >> 5] = sm_;
  __syncthreads();
  float sum = 0.f;
#pragma unroll
  for (int w = 0; w < TPR / 32; ++w) sum += red[w];
  return rsqrtf(sum * (1.0f / (float)D) + eps);
}
static __device__ __forceinline__ u32 norm2(u32 x, u32 w, float r) {
  const u32 lo = f2bf((bf2f(x) * bf2f(w)) * r), hi = f2bf((bf2f(x >> 16) * bf2f(w >> 16)) * r);
  return lo | (hi << 16);
}

// ------------------------------------------------------------------ FA
// dyn smem: [RA*HID bf16 weights][HID bf16 xn][32 f32 red][8 B mbar]
extern "C" __global__ void __launch_bounds__(NT, 1) mla_draft_front_a(const PA p) {
  extern __shared__ __align__(128) unsigned char sm[];
  u16* ws = (u16*)sm;
  u16* xn = (u16*)(sm + RA * HID * 2);
  float* red = (float*)(sm + RA * HID * 2 + HID * 2);
  u64* bar = (u64*)(sm + RA * HID * 2 + HID * 2 + 128);
  const int t = threadIdx.x;
  const u32 b = sa(bar);
  if (t == 0) {
    mbar_init(b, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    mbar_expect(b, RA * HID * 2);
    const unsigned char* src = (const unsigned char*)(p.w + (size_t)blockIdx.x * RA * HID);
    for (int c = 0; c < RA * HID * 2; c += 16384) bulk(sa(sm) + c, src + c, 16384, b);
  }
  // stock schedule for D = 4096: 128 threads x 2 vectors; thread t < 128 holds elements (i*128 + t)*16 .. +16
  u32 wn[16];
  if (t < 128) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint4 v = ldg_nc(p.wn + (i * 128 + t) * 16), u = ldg_nc(p.wn + (i * 128 + t) * 16 + 8);
      wn[8 * i + 0] = v.x; wn[8 * i + 1] = v.y; wn[8 * i + 2] = v.z; wn[8 * i + 3] = v.w;
      wn[8 * i + 4] = u.x; wn[8 * i + 5] = u.y; wn[8 * i + 6] = u.z; wn[8 * i + 7] = u.w;
    }
  }
  pdl_trigger();
  pdl_wait();
  u32 xv[16];
  if (t < 128) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint4 v = ldg_v4(p.x + (i * 128 + t) * 16), u = ldg_v4(p.x + (i * 128 + t) * 16 + 8);
      xv[8 * i + 0] = v.x; xv[8 * i + 1] = v.y; xv[8 * i + 2] = v.z; xv[8 * i + 3] = v.w;
      xv[8 * i + 4] = u.x; xv[8 * i + 5] = u.y; xv[8 * i + 6] = u.z; xv[8 * i + 7] = u.w;
    }
  }
  const float r = p.donorm ? stock_rstd<HID, 128, 2>(xv, p.eps, red) : 0.f;
  if (t < 128) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      u32 o[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) o[j] = p.donorm ? norm2(xv[8 * i + j], wn[8 * i + j], r) : xv[8 * i + j];
      uint4* d = (uint4*)(xn + (i * 128 + t) * 16);
      d[0] = make_uint4(o[0], o[1], o[2], o[3]); d[1] = make_uint4(o[4], o[5], o[6], o[7]);
    }
  }
  __syncthreads();
  mbar_wait(b, 0);
  // RA rows over 8 warps (RA / 8 rows per warp, interleaved), lane l reads 16 B vectors v*32 + l, 4 chains per row
  const int w = t >> 5, l = t & 31;
  constexpr int RW = RA / 8;
  float acc[RW][4];
#pragma unroll
  for (int k = 0; k < RW; ++k) { acc[k][0] = acc[k][1] = acc[k][2] = acc[k][3] = 0.f; }
  const u32 xr = sa(xn);
#pragma unroll
  for (int v = 0; v < HID / 256; ++v) {
    const uint4 xq = lds128(xr + (v * 32 + l) * 16);
#pragma unroll
    for (int k = 0; k < RW; ++k) {
      const uint4 wv = lds128(sa(ws + (w + 8 * k) * HID) + (v * 32 + l) * 16);
      acc[k][v & 3] = dot8(wv, xq, acc[k][v & 3]);
    }
  }
#pragma unroll
  for (int k = 0; k < RW; ++k) {
    float a_ = (acc[k][0] + acc[k][1]) + (acc[k][2] + acc[k][3]);
    a_ = warp_sum(a_);
    if (l == 0) p.out[blockIdx.x * RA + w + 8 * k] = (u16)f2bf(a_);
  }
}

// ------------------------------------------------------------------ FB, clustered (G = 8, one 8-CTA cluster per head)
// grid 8 * (nh + 1), cluster 8. Cluster h < nh, rank r: q_b rows h*256 + r*32 .. +32, the first 16 in REGISTERS
// (warp w rows 2w, 2w+1, lane l vectors l + 32 i, i < 6) and the last 16 in SMEM, plus w_kc[h] cols r*64 .. +64 in
// SMEM, all loaded before the PDL wait (sized to co-reside with FA: ~84 KB SMEM, ~110 regs). q_nope exchanged by DSMEM stores into every rank's qp[256] + one cluster barrier. Cluster nh,
// rank 0: kv norm + E4M3 KV write (no cluster barriers in that cluster).
static __device__ __forceinline__ u32 mapa(u32 a, u32 rank) { u32 r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
static __device__ __forceinline__ void st_cl64(u32 a, u32 x, u32 y) { asm volatile("st.shared::cluster.v2.u32 [%0], {%1, %2};" :: "r"(a), "r"(x), "r"(y) : "memory"); }
static __device__ __forceinline__ void st_cl32(u32 a, u32 x) { asm volatile("st.shared::cluster.u32 [%0], %1;" :: "r"(a), "r"(x) : "memory"); }
static __device__ __forceinline__ void cl_arrive_rlx() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
static __device__ __forceinline__ void cl_arrive_rel() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
static __device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
static __device__ __forceinline__ u32 cl_rank() { u32 r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
#define SC_W2 0
#define SC_W1 (64 * DN * 2)
#define SC_QN (SC_W1 + 16 * QA * 2)
#define SC_QP (SC_QN + QA * 2)
#define SC_RED (SC_QP + DN * 2)
#define SC_BAR (SC_RED + 128)
extern "C" __global__ void __launch_bounds__(NT, 1) mla_draft_qprep_cluster(const PB p) {
  extern __shared__ __align__(128) unsigned char sm[];
  const int t = threadIdx.x, w = t >> 5, l = t & 31;
  float* red = (float*)(sm + SC_RED);
  const int h = blockIdx.x >> 3;
  const u32 r8 = cl_rank();
  if (h == p.nh) {
    if (r8 != 0) return;
    u32 wk[8];
    if (t < 32) {
      const uint4 v = ldg_nc(p.wkvn + t * 16), u = ldg_nc(p.wkvn + t * 16 + 8);
      wk[0] = v.x; wk[1] = v.y; wk[2] = v.z; wk[3] = v.w; wk[4] = u.x; wk[5] = u.y; wk[6] = u.z; wk[7] = u.w;
    }
    pdl_wait();
    u32 xv[8];
    if (t < 32) {
      const uint4 v = ldg_v4(p.lat + QA + t * 16), u = ldg_v4(p.lat + QA + t * 16 + 8);
      xv[0] = v.x; xv[1] = v.y; xv[2] = v.z; xv[3] = v.w; xv[4] = u.x; xv[5] = u.y; xv[6] = u.z; xv[7] = u.w;
    }
    const float r = stock_rstd<KVA, 32, 1>(xv, p.eps_kv, red);
    if (t < 32) {
      u32 o[8], e[4];
#pragma unroll
      for (int j = 0; j < 8; ++j) o[j] = norm2(xv[j], wk[j], r);
      if (p.kvn_out) {
        uint4* d = (uint4*)(p.kvn_out + t * 16);
        d[0] = make_uint4(o[0], o[1], o[2], o[3]); d[1] = make_uint4(o[4], o[5], o[6], o[7]);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        e[j] = f2e4m3(bf2f(o[2 * j])) | (f2e4m3(bf2f(o[2 * j] >> 16)) << 8) | (f2e4m3(bf2f(o[2 * j + 1])) << 16) |
               (f2e4m3(bf2f(o[2 * j + 1] >> 16)) << 24);
      }
      const long long slot = p.loc_i32 ? (long long)((const int*)p.loc)[0] : p.loc[0];
      if (slot != 0) *(uint4*)(p.kv + slot * p.kv_stride + t * 16) = make_uint4(e[0], e[1], e[2], e[3]);
    }
    pdl_trigger();
    return;
  }
  cl_arrive_rlx();  // start barrier (every rank's SMEM is live before any DSMEM store); waited on before the stores
  u64* bar = (u64*)(sm + SC_BAR);
  const u32 b = sa(bar);
  if (t == 0) {
    mbar_init(b, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    mbar_expect(b, 64 * DN * 2 + 16 * QA * 2);
    const unsigned char* s2 = (const unsigned char*)(p.wkc + ((size_t)h * 512 + r8 * 64) * DN);
    bulk(sa(sm) + SC_W2, s2, 16384, b);
    bulk(sa(sm) + SC_W2 + 16384, s2 + 16384, 16384, b);
    // q_b local rows 16 .. 31 -> SMEM (48 KB)
    const unsigned char* s1 = (const unsigned char*)(p.wqb + ((size_t)h * DN + r8 * 32 + 16) * QA);
    for (int c = 0; c < 16 * QA * 2; c += 12288) bulk(sa(sm) + SC_W1 + c, s1 + c, 12288, b);
  }
  // q_b local rows 0 .. 15 -> registers: warp w rows 2w, 2w + 1; it also owns SMEM rows 16 + 2w, 17 + 2w
  uint4 wr[2][6];
  {
    const u16* base = p.wqb + ((size_t)h * DN + r8 * 32 + 2 * w) * QA;
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int i = 0; i < 6; ++i) wr[j][i] = ldg_nc(base + j * QA + (l + 32 * i) * 8);
  }
  u32 wq[8];
  if (t < 96) {
    const uint4 v = ldg_nc(p.wqn + t * 16), u = ldg_nc(p.wqn + t * 16 + 8);
    wq[0] = v.x; wq[1] = v.y; wq[2] = v.z; wq[3] = v.w; wq[4] = u.x; wq[5] = u.y; wq[6] = u.z; wq[7] = u.w;
  }
  pdl_wait();
  u32 qv[8];
  if (t < 96) {
    const uint4 v = ldg_v4(p.lat + t * 16), u = ldg_v4(p.lat + t * 16 + 8);
    qv[0] = v.x; qv[1] = v.y; qv[2] = v.z; qv[3] = v.w; qv[4] = u.x; qv[5] = u.y; qv[6] = u.z; qv[7] = u.w;
  }
  const float r = stock_rstd<QA, 96, 1>(qv, p.eps_q, red);
  if (t < 96) {
    u32 o[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = norm2(qv[j], wq[j], r);
    uint4* d = (uint4*)(sm + SC_QN + t * 32);
    d[0] = make_uint4(o[0], o[1], o[2], o[3]); d[1] = make_uint4(o[4], o[5], o[6], o[7]);
  }
  __syncthreads();
  // q_b dot: 2 register rows + 2 SMEM rows per warp, 2 chains per row
  mbar_wait(b, 0);
  float acc[4][2];
#pragma unroll
  for (int j = 0; j < 4; ++j) { acc[j][0] = acc[j][1] = 0.f; }
  const u32 xr = sa(sm + SC_QN);
  const u32 wsr = sa(sm + SC_W1) + (2 * w) * QA * 2;
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    const uint4 xq = lds128(xr + (l + 32 * i) * 16);
    acc[0][i & 1] = dot8(wr[0][i], xq, acc[0][i & 1]);
    acc[1][i & 1] = dot8(wr[1][i], xq, acc[1][i & 1]);
    acc[2][i & 1] = dot8(lds128(wsr + (l + 32 * i) * 16), xq, acc[2][i & 1]);
    acc[3][i & 1] = dot8(lds128(wsr + QA * 2 + (l + 32 * i) * 16), xq, acc[3][i & 1]);
  }
  u32 hb[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) hb[j] = f2bf(warp_sum(acc[j][0] + acc[j][1]));
  const u32 lo = hb[0] | (hb[1] << 16), hi = hb[2] | (hb[3] << 16);
  const int ra = r8 * 32 + 2 * w, rb_ = r8 * 32 + 16 + 2 * w;  // rows (in the head) of lo and hi
  if (p.qnope_out && l == 0) {
    *(u32*)(p.qnope_out + h * DN + ra) = lo; *(u32*)(p.qnope_out + h * DN + rb_) = hi;
  }
  cl_wait();  // start barrier
  if (l < 8) {
    st_cl32(mapa(sa(sm + SC_QP + ra * 2), (u32)l), lo);
    st_cl32(mapa(sa(sm + SC_QP + rb_ * 2), (u32)l), hi);
  }
  cl_arrive_rel();
  cl_wait();
  // absorbed q: 64 cols; thread t: col t / 4, k quarter t % 4 (8 vectors, bank-staggered order), 2-step reduce
  {
    const int c = t >> 2, q = t & 3;
    const u32 wb = sa(sm) + SC_W2 + c * DN * 2 + q * 128, xb = sa(sm + SC_QP) + q * 128;
    float a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int v = (i + c + 2 * q) & 7;
      const float d = dot8(lds128(wb + v * 16), lds128(xb + v * 16), 0.f);
      if (i & 1) a1 += d; else a0 += d;
    }
    float a_ = a0 + a1;
    a_ += __shfl_xor_sync(0xffffffffu, a_, 1);
    a_ += __shfl_xor_sync(0xffffffffu, a_, 2);
    if (q == 0) p.qout[h * 512 + r8 * 64 + c] = (u8)f2e4m3(bf2f(f2bf(a_)));
  }
  pdl_trigger();
}

// ---- FB, clustered, KV in a 9th warp of cluster 0 (for 16 heads: no extra cluster)
static __device__ __forceinline__ void nb_sync() { asm volatile("bar.sync 1, 256;" ::: "memory"); }  // the 8 q warps
// stock rstd over NT q-thread CTA part with the named barrier (same order as stock_rstd)
template <int D, int TPR, int VPT>
static __device__ __forceinline__ float stock_rstd_nb(const u32 (&xv)[VPT * 8], float eps, float* red) {
  const int t = threadIdx.x;
  float acc0 = 0.f, acc1 = 0.f;
  if (t < TPR) {
#pragma unroll
    for (int i = 0; i < VPT * 8; ++i) {
      const float e0 = bf2f(xv[i]), e1 = bf2f(xv[i] >> 16);
      acc0 = fmaf(e0, e0, acc0); acc1 = fmaf(e1, e1, acc1);
    }
  }
  float sm_ = warp_sum(acc0 + acc1);
  nb_sync();
  if ((t & 31) == 0 && t < TPR) red[t >> 5] = sm_;
  nb_sync();
  float sum = 0.f;
#pragma unroll
  for (int w = 0; w < TPR / 32; ++w) sum += red[w];
  return rsqrtf(sum * (1.0f / (float)D) + eps);
}
// 288 threads: warps 0..7 the head's q work; warp 8 of cluster 0 rank 0 does kv norm + the E4M3 KV write (the other
// ranks' warp 8 only joins the cluster barriers). Grid 8 * nh, cluster 8 (no extra cluster: TP4's 16 heads fit 2
// clusters per GPC next to FA).
extern "C" __global__ void __launch_bounds__(NT + 32, 2) mla_draft_qprep_kv_warp(const PB p) {  // <= 112 regs: 3 warps per SMSP next to FA
  extern __shared__ __align__(128) unsigned char sm[];
  const int t = threadIdx.x, w = t >> 5, l = t & 31;
  float* red = (float*)(sm + SC_RED);
  const int h = blockIdx.x >> 3;
  const u32 r8 = cl_rank();
  if (w == 8) {
    cl_arrive_rlx();
    if (h == 0 && r8 == 0) {
      u32 wk[8];
      {
        const uint4 v = ldg_nc(p.wkvn + l * 16), u = ldg_nc(p.wkvn + l * 16 + 8);
        wk[0] = v.x; wk[1] = v.y; wk[2] = v.z; wk[3] = v.w; wk[4] = u.x; wk[5] = u.y; wk[6] = u.z; wk[7] = u.w;
      }
      pdl_wait();
      u32 xv[8];
      {
        const uint4 v = ldg_v4(p.lat + QA + l * 16), u = ldg_v4(p.lat + QA + l * 16 + 8);
        xv[0] = v.x; xv[1] = v.y; xv[2] = v.z; xv[3] = v.w; xv[4] = u.x; xv[5] = u.y; xv[6] = u.z; xv[7] = u.w;
      }
      // stock schedule for 512: 32 threads x 1 vector, one warp: sum = warp_sum(acc0 + acc1) (warps 0..0)
      float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float e0 = bf2f(xv[i]), e1 = bf2f(xv[i] >> 16);
        acc0 = fmaf(e0, e0, acc0); acc1 = fmaf(e1, e1, acc1);
      }
      float sum = 0.f;
      sum += warp_sum(acc0 + acc1);
      const float r = rsqrtf(sum * (1.0f / (float)KVA) + p.eps_kv);
      u32 o[8], e[4];
#pragma unroll
      for (int j = 0; j < 8; ++j) o[j] = norm2(xv[j], wk[j], r);
      if (p.kvn_out) {
        uint4* d = (uint4*)(p.kvn_out + l * 16);
        d[0] = make_uint4(o[0], o[1], o[2], o[3]); d[1] = make_uint4(o[4], o[5], o[6], o[7]);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        e[j] = f2e4m3(bf2f(o[2 * j])) | (f2e4m3(bf2f(o[2 * j] >> 16)) << 8) | (f2e4m3(bf2f(o[2 * j + 1])) << 16) |
               (f2e4m3(bf2f(o[2 * j + 1] >> 16)) << 24);
      }
      const long long slot = p.loc_i32 ? (long long)((const int*)p.loc)[0] : p.loc[0];
      if (slot != 0) *(uint4*)(p.kv + slot * p.kv_stride + l * 16) = make_uint4(e[0], e[1], e[2], e[3]);
    }
    cl_wait();
    cl_arrive_rel();
    cl_wait();
    pdl_trigger();
    return;
  }
  cl_arrive_rlx();  // start barrier (every rank's SMEM is live before any DSMEM store); waited on before the stores
  u64* bar = (u64*)(sm + SC_BAR);
  const u32 b = sa(bar);
  if (t == 0) {
    mbar_init(b, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    mbar_expect(b, 64 * DN * 2 + 16 * QA * 2);
    const unsigned char* s2 = (const unsigned char*)(p.wkc + ((size_t)h * 512 + r8 * 64) * DN);
    bulk(sa(sm) + SC_W2, s2, 16384, b);
    bulk(sa(sm) + SC_W2 + 16384, s2 + 16384, 16384, b);
    // q_b local rows 16 .. 31 -> SMEM (48 KB)
    const unsigned char* s1 = (const unsigned char*)(p.wqb + ((size_t)h * DN + r8 * 32 + 16) * QA);
    for (int c = 0; c < 16 * QA * 2; c += 12288) bulk(sa(sm) + SC_W1 + c, s1 + c, 12288, b);
  }
  // q_b local rows 0 .. 15 -> registers: warp w rows 2w, 2w + 1; it also owns SMEM rows 16 + 2w, 17 + 2w
  uint4 wr[2][6];
  {
    const u16* base = p.wqb + ((size_t)h * DN + r8 * 32 + 2 * w) * QA;
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int i = 0; i < 6; ++i) wr[j][i] = ldg_nc(base + j * QA + (l + 32 * i) * 8);
  }
  u32 wq[8];
  if (t < 96) {
    const uint4 v = ldg_nc(p.wqn + t * 16), u = ldg_nc(p.wqn + t * 16 + 8);
    wq[0] = v.x; wq[1] = v.y; wq[2] = v.z; wq[3] = v.w; wq[4] = u.x; wq[5] = u.y; wq[6] = u.z; wq[7] = u.w;
  }
  pdl_wait();
  u32 qv[8];
  if (t < 96) {
    const uint4 v = ldg_v4(p.lat + t * 16), u = ldg_v4(p.lat + t * 16 + 8);
    qv[0] = v.x; qv[1] = v.y; qv[2] = v.z; qv[3] = v.w; qv[4] = u.x; qv[5] = u.y; qv[6] = u.z; qv[7] = u.w;
  }
  const float r = stock_rstd_nb<QA, 96, 1>(qv, p.eps_q, red);
  if (t < 96) {
    u32 o[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = norm2(qv[j], wq[j], r);
    uint4* d = (uint4*)(sm + SC_QN + t * 32);
    d[0] = make_uint4(o[0], o[1], o[2], o[3]); d[1] = make_uint4(o[4], o[5], o[6], o[7]);
  }
  nb_sync();
  // q_b dot: 2 register rows + 2 SMEM rows per warp, 2 chains per row
  mbar_wait(b, 0);
  float acc[4][2];
#pragma unroll
  for (int j = 0; j < 4; ++j) { acc[j][0] = acc[j][1] = 0.f; }
  const u32 xr = sa(sm + SC_QN);
  const u32 wsr = sa(sm + SC_W1) + (2 * w) * QA * 2;
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    const uint4 xq = lds128(xr + (l + 32 * i) * 16);
    acc[0][i & 1] = dot8(wr[0][i], xq, acc[0][i & 1]);
    acc[1][i & 1] = dot8(wr[1][i], xq, acc[1][i & 1]);
    acc[2][i & 1] = dot8(lds128(wsr + (l + 32 * i) * 16), xq, acc[2][i & 1]);
    acc[3][i & 1] = dot8(lds128(wsr + QA * 2 + (l + 32 * i) * 16), xq, acc[3][i & 1]);
  }
  u32 hb[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) hb[j] = f2bf(warp_sum(acc[j][0] + acc[j][1]));
  const u32 lo = hb[0] | (hb[1] << 16), hi = hb[2] | (hb[3] << 16);
  const int ra = r8 * 32 + 2 * w, rb_ = r8 * 32 + 16 + 2 * w;  // rows (in the head) of lo and hi
  if (p.qnope_out && l == 0) {
    *(u32*)(p.qnope_out + h * DN + ra) = lo; *(u32*)(p.qnope_out + h * DN + rb_) = hi;
  }
  cl_wait();  // start barrier
  if (l < 8) {
    st_cl32(mapa(sa(sm + SC_QP + ra * 2), (u32)l), lo);
    st_cl32(mapa(sa(sm + SC_QP + rb_ * 2), (u32)l), hi);
  }
  cl_arrive_rel();
  cl_wait();
  // absorbed q: 64 cols; thread t: col t / 4, k quarter t % 4 (8 vectors, bank-staggered order), 2-step reduce
  {
    const int c = t >> 2, q = t & 3;
    const u32 wb = sa(sm) + SC_W2 + c * DN * 2 + q * 128, xb = sa(sm + SC_QP) + q * 128;
    float a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int v = (i + c + 2 * q) & 7;
      const float d = dot8(lds128(wb + v * 16), lds128(xb + v * 16), 0.f);
      if (i & 1) a1 += d; else a0 += d;
    }
    float a_ = a0 + a1;
    a_ += __shfl_xor_sync(0xffffffffu, a_, 1);
    a_ += __shfl_xor_sync(0xffffffffu, a_, 2);
    if (q == 0) p.qout[h * 512 + r8 * 64 + c] = (u8)f2e4m3(bf2f(f2bf(a_)));
  }
  pdl_trigger();
}
"""


# FA: 128 CTAs x 16 rows of the fused q/kv_a GEMV.
_NCTA_A = 128


@functools.lru_cache(maxsize=None)
def _kernels(nh: int):
    from sgl_nvidia_mega.common import jit

    ra = 2048 // _NCTA_A
    assert (ra * HID * 2) % 16384 == 0
    major, minor = torch.cuda.get_device_capability()
    opts = ("-std=c++17", f"-DRA={ra}")
    cubin = jit.compile_source(
        SOURCE, f"mla_draft_front_a{_NCTA_A}", f"sm_{major}{minor}a", opts
    )
    smem_a = ra * HID * 2 + HID * 2 + 128 + 16
    ka = jit.load(cubin, "mla_draft_front_a", (256, 1, 1), smem_a)
    # Up to 8 heads the KV row gets its own cluster (8 * (nh + 1) CTAs still fit two clusters per GPC next to FA);
    # above, a 9th warp of cluster 0 does it.
    sm_c = 64 * DN * 2 + 16 * QA * 2 + QA * 2 + DN * 2 + 128 + 16
    if nh > 8:
        kb = jit.load(cubin, "mla_draft_qprep_kv_warp", (288, 1, 1), sm_c)
    else:
        kb = jit.load(cubin, "mla_draft_qprep_cluster", (256, 1, 1), sm_c)
    cu = jit.driver()
    A = cu.CUfunction_attribute
    for k in (
        ka,
        kb,
    ):  # max shared carveout, so FA and FB co-reside next to the previous kernel
        jit.check(
            cu.cuFuncSetAttribute(
                k.function, A.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100
            ),
            "carveout",
        )
    return ka, kb


class _PA(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ("x", "wn", "w", "out")] + [
        ("eps", ctypes.c_float),
        ("donorm", ctypes.c_int),
    ]


class _PB(ctypes.Structure):
    _fields_ = [
        (n, ctypes.c_void_p)
        for n in (
            "lat",
            "wqn",
            "wkvn",
            "wqb",
            "wkc",
            "qout",
            "kv",
            "loc",
            "qnope_out",
            "kvn_out",
        )
    ] + [
        ("kv_stride", ctypes.c_longlong),
        ("eps_q", ctypes.c_float),
        ("eps_kv", ctypes.c_float),
        ("nh", ctypes.c_int),
        ("loc_i32", ctypes.c_int),
    ]


def _p(t):
    return 0 if t is None else t.data_ptr()


class MlaDraftFront:
    """Holds the weights in the kernels' layouts and the latent buffer; one instance per draft layer."""

    def __init__(
        self, w_in_norm, w_qkva, w_qn, w_kvn, w_qb, w_kc, *, eps, eps_q, eps_kv
    ):
        # w_qkva [2048, 4096]; w_qb [nh*256, 1536]; w_kc logical [nh, 256 k, 512 c] (any strides)
        dev = w_qkva.device
        self.nh = w_qb.shape[0] // DN
        assert w_qkva.shape == (QA + KVA, HID) and w_qb.shape == (self.nh * DN, QA)
        assert tuple(w_kc.shape) == (self.nh, DN, 512)
        self.w_in_norm = w_in_norm.contiguous()
        self.w_qkva = w_qkva.contiguous()
        self.w_qn, self.w_kvn = w_qn.contiguous(), w_kvn.contiguous()
        self.w_qb = w_qb.contiguous()
        self.w_kc_t = w_kc.transpose(1, 2).contiguous()  # [nh, 512 c, 256 k]
        self.eps, self.eps_q, self.eps_kv = float(eps), float(eps_q), float(eps_kv)
        self.grid_b = 8 * self.nh if self.nh > 8 else 8 * (self.nh + 1)
        self.lat = torch.empty(QA + KVA, dtype=torch.bfloat16, device=dev)
        _kernels(self.nh)

    def front_a(self, x, donorm=True):
        """FA: [4096] bf16 layer input (normed here when ``donorm``) -> the [2048] latent."""
        from sgl_nvidia_mega.common import jit

        ka, _ = _kernels(self.nh)
        assert x.dtype == torch.bfloat16 and x.numel() == HID and x.is_contiguous()
        A = _PA(
            x=_p(x),
            wn=_p(self.w_in_norm),
            w=_p(self.w_qkva),
            out=_p(self.lat),
            eps=self.eps,
            donorm=int(bool(donorm)),
        )
        jit.launch(ka, (_NCTA_A, 1, 1), [A], torch.cuda.current_stream().cuda_stream)
        return self.lat

    def qprep(self, qout, kv, loc, kv_stride, *, qnope_out, kvn_out):
        """FB: the E4M3 absorbed q into ``qout``, the E4M3 KV row into ``kv`` at ``loc``; bf16 q_nope and normed
        kv into ``qnope_out`` / ``kvn_out``."""
        from sgl_nvidia_mega.common import jit

        _, kb = _kernels(self.nh)
        assert qout.dtype == torch.uint8 and qout.numel() == self.nh * 512
        assert kv.dtype == torch.uint8
        B = _PB(
            lat=_p(self.lat),
            wqn=_p(self.w_qn),
            wkvn=_p(self.w_kvn),
            wqb=_p(self.w_qb),
            wkc=_p(self.w_kc_t),
            qout=_p(qout),
            kv=_p(kv),
            loc=_p(loc),
            qnope_out=_p(qnope_out),
            kvn_out=_p(kvn_out),
            kv_stride=int(kv_stride),
            eps_q=self.eps_q,
            eps_kv=self.eps_kv,
            nh=self.nh,
            loc_i32=int(loc.dtype == torch.int32),
        )
        jit.launch(
            kb,
            (self.grid_b, 1, 1),
            [B],
            torch.cuda.current_stream().cuda_stream,
            cluster=(8, 1, 1),
        )
