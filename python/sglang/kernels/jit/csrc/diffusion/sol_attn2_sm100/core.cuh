// SPDX-License-Identifier: Apache-2.0
// Adapted from NVlabs/Sana (techniques/sparse_backends/sol_attn2/sm103/core.cu,
// commit 03bd0029455e1295cd9055352c7ea67bc2adfb9d + T16 calibration from PR #654),
// ported to SM100a (B200) with coalesced tmem_ld32_raw, early mb_se release,
// software FMNMX3 max reductions, and FMALITE grid_pair clamping.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace sglang::sol_attn2_sm100::detail {

// Rebase the code grid by an exact factor of 2^15 before byte conversion.
// High-dynamic-range +1-octave scale with branchless cvt.rpi overflow guard.
__device__ __forceinline__ void
chunk_e4b_scale_u8(float m_raw, float sl8, float nk_row, float base_cb, uint32_t& sf_byte, uint32_t& cb_packed) {
  const float t = fmaf(m_raw, sl8, nk_row);
  int b;
  float t_ceil;
  asm("{\n.reg .f32 f;\nadd.rm.f32 f, %2, 0f4B400000;\nmov.b32 %0, f;\ncvt.rpi.f32.f32 %1, %2;\n}"
      : "=r"(b), "=f"(t_ceil)
      : "f"(t));
  int c = (b & 0x007FFFFF) - 0x00400000;
  c = max(0, min(158, c));
  const float units = __uint_as_float(static_cast<uint32_t>(c + 1000) << 20);
  const int low = max(1, __float2int_rn(units));
  const int code = (c < 40) ? low : c + 8 - 40;
  sf_byte = (t < 0.0f) ? 0u : static_cast<uint32_t>(code);
  const float c_shift = (t >= 159.0f) ? t_ceil : static_cast<float>(c);
  cb_packed = __float_as_uint(fmaf(c_shift, -0.1875f / 512.0f, base_cb));
}

__device__ __forceinline__ uint32_t e4b_word8_u8(
    float x0, float x1, float x2, float x3, float x4, float x5, float x6, float x7, uint64_t sv64, uint64_t bv64) {
  uint32_t w;
  asm("{\n.reg .b64 x01,x23,x45,x67,r0,r1,r2,r3;\n.reg .f32 f0,f1,f2,f3,f4,f5,f6,f7;\n"
      ".reg .b16 he0,ho0,he1,ho1; .reg .b32 ev,od;\n"
      "mov.b64 x01,{%1,%2}; mov.b64 x23,{%3,%4}; mov.b64 x45,{%5,%6}; mov.b64 x67,{%7,%8};\n"
      "fma.rn.f32x2 r0,x01,%9,%10; fma.rn.f32x2 r1,x23,%9,%10;"
      " fma.rn.f32x2 r2,x45,%9,%10; fma.rn.f32x2 r3,x67,%9,%10;\n"
      "mov.b64 {f0,f1},r0; mov.b64 {f2,f3},r1; mov.b64 {f4,f5},r2; mov.b64 {f6,f7},r3;\n"
      "cvt.rn.satfinite.relu.e4m3x2.f32 he0,f2,f0; cvt.rn.satfinite.relu.e4m3x2.f32 ho0,f3,f1;\n"
      "cvt.rn.satfinite.relu.e4m3x2.f32 he1,f6,f4; cvt.rn.satfinite.relu.e4m3x2.f32 ho1,f7,f5;\n"
      "mov.b32 ev,{he0,he1}; mov.b32 od,{ho0,ho1};\n"
      "mad.lo.u32 %0,od,16,ev;\n}\n"
      : "=r"(w)
      : "f"(x0), "f"(x1), "f"(x2), "f"(x3), "f"(x4), "f"(x5), "f"(x6), "f"(x7), "l"(sv64), "l"(bv64));
  return w;
}

__device__ __forceinline__ void cp_async_ca_8(uint32_t d_smem, const void* s_glob) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(d_smem), "l"(s_glob) : "memory");
}

__device__ __forceinline__ void cp_async_mbar_arrive(uint32_t mbar_smem) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(mbar_smem) : "memory");
}

__device__ __forceinline__ uint32_t bit8_to_nibblemask(uint32_t m8) {
  uint32_t x = (m8 | (m8 << 12)) & 0x000F000Fu;
  x = (x | (x << 6)) & 0x03030303u;
  x = (x | (x << 3)) & 0x11111111u;
  return x * 0xFu;
}

__device__ __forceinline__ void mbar_init(uint32_t a, uint32_t c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(c) : "memory");
}

__device__ __forceinline__ void mbar_expect_tx(uint32_t a, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" ::"r"(a), "r"(tx) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint32_t a) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(a) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t ph) {
  asm volatile(
      "{\n.reg .pred P;\nL_W:\n"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P, [%0], %1;\n"
      "@P bra.uni L_D;\nbra.uni L_W;\nL_D:\n}\n" ::"r"(a),
      "r"(ph)
      : "memory");
}

__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t nb, uint32_t mb) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src),
               "r"(nb),
               "r"(mb)
               : "memory");
}

__device__ __forceinline__ void tcgen05_commit(uint32_t mb) {
  asm volatile(
      "{\n.reg .pred e;\nelect.sync _|e, 0xFFFFFFFF;\n"
      "@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n}\n" ::"r"(mb)
      : "memory");
}

__device__ __forceinline__ void tcgen05_cp_sf_512b(uint32_t s, uint32_t t) {
  asm volatile(
      "{\n.reg .pred e;\n.reg .b32 l0,dh;\n.reg .b64 d;\nelect.sync _|e,0xFFFFFFFF;\n"
      "shr.u32 l0,%0,4; and.b32 l0,l0,0x3FFF; or.b32 l0,l0,0x10000; mov.b32 dh,0x00004008; mov.b64 d,{l0,dh};\n"
      "@e tcgen05.cp.cta_group::1.32x128b.warpx4 [%1],d;\n}\n" ::"r"(s),
      "r"(t)
      : "memory");
}

__device__ __forceinline__ void tcgen05_cp_sf_1kb(uint32_t s, uint32_t t) {
  asm volatile(
      "{\n.reg .pred e;\n.reg .b32 l0,l1,dh,t0,t1;\n.reg .b64 d0,d1;\nelect.sync _|e,0xFFFFFFFF;\n"
      "shr.u32 l0,%0,4; and.b32 l0,l0,0x3FFF; or.b32 l0,l0,0x10000; add.u32 l1,l0,32; mov.b32 dh,0x00004008;\n"
      "mov.b64 d0,{l0,dh}; mov.b64 d1,{l1,dh}; mov.b32 t0,%1; add.u32 t1,%1,4;\n"
      "@e tcgen05.cp.cta_group::1.32x128b.warpx4 [t0],d0;\n"
      "@e tcgen05.cp.cta_group::1.32x128b.warpx4 [t1],d1;\n}\n" ::"r"(s),
      "r"(t)
      : "memory");
}

__device__ __forceinline__ void mma_qk4_m128n256k128(uint32_t s, uint32_t sfa, uint32_t sfb, uint32_t sq, uint32_t sk) {
  constexpr uint32_t id = (32u << 17) | (8u << 24);
  asm volatile(
      "{\n.reg .pred e;\n.reg .b32 a0,a1,b0,b1,dh,sa1,sb1;\n.reg .b64 da0,da1,db0,db1;\n"
      "elect.sync _|e,0xFFFFFFFF;\n"
      "shr.u32 a0,%3,4; and.b32 a0,a0,0x3FFF; or.b32 a0,a0,0x00080000; add.u32 a1,a0,16;\n"
      "shr.u32 b0,%4,4; and.b32 b0,b0,0x3FFF; or.b32 b0,b0,0x00080000; add.u32 b1,b0,16;\n"
      "mov.b32 dh,0x00004020; mov.b64 da0,{a0,dh}; mov.b64 da1,{a1,dh}; mov.b64 db0,{b0,dh}; mov.b64 db1,{b1,dh};\n"
      "add.u32 sa1,%1,4; add.u32 sb1,%2,8;\n"
      "@e tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0],da0,db0,%5,[%1],[%2],0;\n"
      "@e tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0],da1,db1,%5,[sa1],[sb1],1;\n}\n" ::"r"(s),
      "r"(sfa),
      "r"(sfb),
      "r"(sq),
      "r"(sk),
      "r"(id)
      : "memory");
}

__device__ __forceinline__ void mma_qk4_m128n16k128(uint32_t s, uint32_t sfa, uint32_t sfb, uint32_t sa, uint32_t sb) {
  constexpr uint32_t id = (2u << 17) | (8u << 24);
  asm volatile(
      "{\n.reg .pred e;\n.reg .b32 a0,a1,b0,b1,dh,sa1,sb1;\n.reg .b64 da0,da1,db0,db1;\n"
      "elect.sync _|e,0xFFFFFFFF;\n"
      "shr.u32 a0,%3,4; and.b32 a0,a0,0x3FFF; or.b32 a0,a0,0x00080000; add.u32 a1,a0,16;\n"
      "shr.u32 b0,%4,4; and.b32 b0,b0,0x3FFF; or.b32 b0,b0,0x00080000; add.u32 b1,b0,16;\n"
      "mov.b32 dh,0x00004020; mov.b64 da0,{a0,dh}; mov.b64 da1,{a1,dh}; mov.b64 db0,{b0,dh}; mov.b64 db1,{b1,dh};\n"
      "add.u32 sa1,%1,8; add.u32 sb1,%2,4;\n"
      "@e tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0],da0,db0,%5,[%1],[%2],0;\n"
      "@e tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0],da1,db1,%5,[sa1],[sb1],1;\n}\n" ::"r"(s),
      "r"(sfa),
      "r"(sfb),
      "r"(sa),
      "r"(sb),
      "r"(id)
      : "memory");
}

// V, its 512-byte scale region, then eight fixed denominator columns (col 144 holds denom).
__device__ __forceinline__ void
mma_pv_staged(uint32_t o, uint32_t p, uint32_t sv, uint32_t sfa, uint32_t sfv, int acc) {
  constexpr uint32_t ido = (1u << 7) | (19u << 17) | (8u << 24);
  asm volatile(
      "{\n.reg .pred e,pr;\n.reg .b32 b0,b1,dh,p1,sa1,sb1;\n.reg .b64 db0,db1;\n"
      "elect.sync _|e,0xFFFFFFFF; setp.ne.b32 pr,%5,0;\n"
      "shr.u32 b0,%2,4; and.b32 b0,b0,0x3FFF; or.b32 b0,b0,0x00080000; add.u32 b1,b0,304;\n"
      "mov.b32 dh,0x00004010; mov.b64 db0,{b0,dh}; mov.b64 db1,{b1,dh};\n"
      "add.u32 p1,%1,8; add.u32 sa1,%3,4; add.u32 sb1,%4,32;\n"
      "@e tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0],[%1],db0,%6,[%3],[%4],pr;\n"
      "@e tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0],[p1],db1,%6,[sa1],[sb1],1;\n}\n" ::"r"(o),
      "r"(p),
      "r"(sv),
      "r"(sfa),
      "r"(sfv),
      "r"(acc),
      "r"(ido)
      : "memory");
}

__device__ __forceinline__ uint64_t t16_broadcast(float v) {
  uint64_t result;
  asm("mov.b64 %0, {%1,%1};" : "=l"(result) : "f"(v));
  return result;
}

__device__ __forceinline__ uint32_t t16_scale4(float a, float b, float c, float d) {
  uint32_t out;
  asm("{ .reg .b16 lo, hi;"
      " cvt.rn.satfinite.relu.e4m3x2.f32 lo, %2, %1;"
      " cvt.rn.satfinite.relu.e4m3x2.f32 hi, %4, %3;"
      " mov.b32 %0, {lo,hi}; }"
      : "=r"(out)
      : "f"(a), "f"(b), "f"(c), "f"(d));
  return out;
}

__device__ __forceinline__ float2 t16_muladd(float2 a, float x, float2 b) {
  float2 z;
  asm("{ .reg .b64 v,u,w,d; mov.b64 v,{%2,%3}; mov.b64 u,{%4,%4}; mov.b64 w,{%5,%6};"
      " fma.rn.f32x2 d,v,u,w; mov.b64 {%0,%1},d; }"
      : "=f"(z.x), "=f"(z.y)
      : "f"(a.x), "f"(a.y), "f"(x), "f"(b.x), "f"(b.y));
  return z;
}

// Route T16 grid clamping through FMALITE (max/min.f32) and packed FADD2 to offload
// ALU pressure on SM100a. Clamped cx/cy stay in [49152.0625, 49152.6171875].
__device__ __forceinline__ float2 grid_pair(float2 t, float& a, float& b) {
  float2 y;
  asm("{ .reg .b64 x,a,r; mov.b64 x,{%2,%3}; mov.b64 a,{%4,%4};"
      " add.rm.f32x2 r,x,a; mov.b64 {%0,%1},r; }"
      : "=f"(y.x), "=f"(y.y)
      : "f"(t.x), "f"(t.y), "f"(49152.f));
  float cx;
  float cy;
  asm("max.f32 %0, %1, 0f47400010;" : "=f"(cx) : "f"(y.x));
  asm("min.f32 %0, %1, 0f4740009e;" : "=f"(cx) : "f"(cx));
  asm("max.f32 %0, %1, 0f47400010;" : "=f"(cy) : "f"(y.y));
  asm("min.f32 %0, %1, 0f4740009e;" : "=f"(cy) : "f"(cy));
  a = __uint_as_float((__float_as_uint(cx) + 928u) << 20);
  b = __uint_as_float((__float_as_uint(cy) + 928u) << 20);
  float2 off;
  asm("{ .reg .b64 c,m,r; mov.b64 c,{%2,%3}; mov.b64 m,{%4,%4};"
      " add.rn.f32x2 r,c,m; mov.b64 {%0,%1},r; }"
      : "=f"(off.x), "=f"(off.y)
      : "f"(cx), "f"(cy), "f"(-49152.f));
  return off;
}

__device__ __forceinline__ float fmax3(float a, float b, float c) {
  float r;
  asm("max.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
  return r;
}

// Minimum 7 FMNMX3 + 1 FMNMX tree for SM100a where tcgen05.ld.red is absent.
__device__ __forceinline__ float reduce_max16(const float* d) {
  const float a0 = fmax3(d[0], d[1], d[2]);
  const float a1 = fmax3(d[3], d[4], d[5]);
  const float a2 = fmax3(d[6], d[7], d[8]);
  const float a3 = fmax3(d[9], d[10], d[11]);
  const float a4 = fmax3(d[12], d[13], d[14]);
  const float b0 = fmax3(a0, a1, a2);
  const float b1 = fmax3(a3, a4, d[15]);
  return fmaxf(b0, b1);
}

__device__ __forceinline__ float reduce_max32(const float* d) {
  return fmaxf(reduce_max16(d), reduce_max16(d + 16));
}

__device__ __forceinline__ void tmem_ld32_raw(uint32_t a, float d[32]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x32.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
      : "=f"(d[0]),
        "=f"(d[1]),
        "=f"(d[2]),
        "=f"(d[3]),
        "=f"(d[4]),
        "=f"(d[5]),
        "=f"(d[6]),
        "=f"(d[7]),
        "=f"(d[8]),
        "=f"(d[9]),
        "=f"(d[10]),
        "=f"(d[11]),
        "=f"(d[12]),
        "=f"(d[13]),
        "=f"(d[14]),
        "=f"(d[15]),
        "=f"(d[16]),
        "=f"(d[17]),
        "=f"(d[18]),
        "=f"(d[19]),
        "=f"(d[20]),
        "=f"(d[21]),
        "=f"(d[22]),
        "=f"(d[23]),
        "=f"(d[24]),
        "=f"(d[25]),
        "=f"(d[26]),
        "=f"(d[27]),
        "=f"(d[28]),
        "=f"(d[29]),
        "=f"(d[30]),
        "=f"(d[31])
      : "r"(a)
      : "memory");
}

__device__ __forceinline__ void tmem_ld16(uint32_t a, float d[16]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
      : "=f"(d[0]),
        "=f"(d[1]),
        "=f"(d[2]),
        "=f"(d[3]),
        "=f"(d[4]),
        "=f"(d[5]),
        "=f"(d[6]),
        "=f"(d[7]),
        "=f"(d[8]),
        "=f"(d[9]),
        "=f"(d[10]),
        "=f"(d[11]),
        "=f"(d[12]),
        "=f"(d[13]),
        "=f"(d[14]),
        "=f"(d[15])
      : "r"(a)
      : "memory");
}

__device__ __forceinline__ float tmem_ld1(uint32_t a) {
  float v;
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];" : "=f"(v) : "r"(a) : "memory");
  return v;
}

__device__ __forceinline__ void tmem_st1(uint32_t a, uint32_t v) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};" ::"r"(a), "r"(v) : "memory");
}

__device__ __forceinline__ void tmem_st1_f(uint32_t a, float v) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x1.b32 [%0], {%1};" ::"r"(a), "f"(v) : "memory");
}

__device__ __forceinline__ void tmem_st16(uint32_t a, const uint32_t d[16]) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x16.b32 "
      "[%0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};" ::"r"(a),
      "r"(d[0]),
      "r"(d[1]),
      "r"(d[2]),
      "r"(d[3]),
      "r"(d[4]),
      "r"(d[5]),
      "r"(d[6]),
      "r"(d[7]),
      "r"(d[8]),
      "r"(d[9]),
      "r"(d[10]),
      "r"(d[11]),
      "r"(d[12]),
      "r"(d[13]),
      "r"(d[14]),
      "r"(d[15])
      : "memory");
}

__device__ __forceinline__ void tmem_st16_f(uint32_t a, const float d[16]) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x16.b32 "
      "[%0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};" ::"r"(a),
      "f"(d[0]),
      "f"(d[1]),
      "f"(d[2]),
      "f"(d[3]),
      "f"(d[4]),
      "f"(d[5]),
      "f"(d[6]),
      "f"(d[7]),
      "f"(d[8]),
      "f"(d[9]),
      "f"(d[10]),
      "f"(d[11]),
      "f"(d[12]),
      "f"(d[13]),
      "f"(d[14]),
      "f"(d[15])
      : "memory");
}

__device__ __forceinline__ int diag_first_id(int ep, int b_diag) {
  if (ep == 0) return b_diag;
  if (ep == 1) return (b_diag == 0) ? 1 : 0;
  return (b_diag == 0) ? ep : ((ep - 1 < b_diag) ? (ep - 1) : ep);
}

// Shared storage for the unified K5/V4 sparse + exact pipeline.
template <int kStgK, int kStgV, int kMaxEx>
struct alignas(1024) SmemTrueV3 {
  alignas(1024) uint8_t sQ[2][11264];
  alignas(1024) uint8_t sK[kStgK][18432];
  alignas(1024) uint8_t sV[kStgV][9728];
  alignas(128) __nv_bfloat16 sApxEx[kMaxEx][128];
  alignas(128) uint32_t sSfOnes[128];
  float sPairMax[2][2][128];
  uint32_t sBits[kStgK == 5 ? 5 : 4][2][4];
  uint32_t sExBlk[2][260];
  uint8_t sExCol[8][2][132];
  uint32_t sKeepNib[8][2][16];
  int32_t sExHalfCnt[8][2];
  uint32_t sRouteMeta[8];
  int32_t sTileId[2];
  int32_t sWcnt[2][4];
  alignas(8) uint64_t mb_qf[2], mb_qe[2], mb_trdy[2], mb_tfree[2];
  alignas(8) uint64_t mb_kf[kStgK], mb_ke[kStgK], mb_sfk_rdy[kStgK], mb_vf[kStgV], mb_ve[kStgV];
  alignas(8) uint64_t mb_sf, mb_se, mb_pf[2], mb_pe[2], mb_br, mb_apx_rdy;
  alignas(8) uint64_t mb_rt, mb_rt_done, mb_route_rdy[8], mb_b_wg[2], mb_b_w13[2], mb_odone, mb_ofree;
  uint32_t tbase;
  alignas(16) float sLimit[8][16];
};
inline constexpr size_t kCoreSmemBytes = sizeof(SmemTrueV3<5, 4, 256>);
static_assert(kCoreSmemBytes <= 232448u, "SmemTrueV3 exceeds 227 KB opt-in SMEM");

__device__ __forceinline__ int4 load_exact_ids(const uint32_t* p) {
  int4 b;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
               : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(p)))
               : "memory");
  return b;
}

template <typename SmemT, int kStgK>
__device__ __forceinline__ void w12_issue_exact_v3(
    SmemT& sm, const uint8_t* kh, const uint8_t* sfh, int lane, int eb, int n_ex, uint32_t& ki, uint32_t& kph) {
  const int n_ep = (n_ex + 3) >> 2;
  __syncwarp();
#pragma unroll 1
  for (int ep = 0; ep < n_ep; ++ep) {
    const int4 ids = load_exact_ids(&sm.sExBlk[eb][4 * ep]);
    const int b0 = ids.x;
    const int b1 = ids.y;
    const int b2 = ids.z;
    const int b3 = ids.w;
    if (lane == 0) mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_ke[ki])), kph);
    __syncwarp();
    const uint32_t sk = static_cast<uint32_t>(__cvta_generic_to_shared(sm.sK[ki]));
    const uint32_t kf = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_kf[ki]));
    const bool all4 = (b1 == b0 + 1 && b2 == b0 + 2 && b3 == b0 + 3);
    if (lane == 0) {
      mbar_expect_tx(kf, 16384u);
      const bool near0 = b1 == b0 + 1;
      const bool near2 = b3 == b2 + 1;
      bulk_g2s(sk, kh + static_cast<size_t>(b0) * 4096, all4 ? 16384u : (near0 ? 8192u : 4096u), kf);
      if (!all4) {
        if (!near0) bulk_g2s(sk + 4096u, kh + static_cast<size_t>(b1) * 4096, 4096u, kf);
        bulk_g2s(sk + 8192u, kh + static_cast<size_t>(b2) * 4096, near2 ? 8192u : 4096u, kf);
        if (!near2) bulk_g2s(sk + 12288u, kh + static_cast<size_t>(b3) * 4096, 4096u, kf);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    const uint8_t* sf0 = sfh + static_cast<size_t>(b0) * 512;
    const uint8_t* sf1 = sfh + static_cast<size_t>(b1) * 512;
    const uint8_t* sf2 = sfh + static_cast<size_t>(b2) * 512;
    const uint8_t* sf3 = sfh + static_cast<size_t>(b3) * 512;
    const uint32_t dst = sk + 16384u;
    cp_async_ca_8(dst + static_cast<uint32_t>((2 * lane + 0) * 8), sf0 + lane * 8);
    cp_async_ca_8(dst + static_cast<uint32_t>((2 * lane + 1) * 8), sf1 + lane * 8);
    cp_async_ca_8(dst + static_cast<uint32_t>((64 + 2 * lane + 0) * 8), sf2 + lane * 8);
    cp_async_ca_8(dst + static_cast<uint32_t>((64 + 2 * lane + 1) * 8), sf3 + lane * 8);
    cp_async_ca_8(dst + static_cast<uint32_t>((128 + 2 * lane + 0) * 8), sf0 + (32 + lane) * 8);
    cp_async_ca_8(dst + static_cast<uint32_t>((128 + 2 * lane + 1) * 8), sf1 + (32 + lane) * 8);
    cp_async_ca_8(dst + static_cast<uint32_t>((192 + 2 * lane + 0) * 8), sf2 + (32 + lane) * 8);
    cp_async_ca_8(dst + static_cast<uint32_t>((192 + 2 * lane + 1) * 8), sf3 + (32 + lane) * 8);
    cp_async_mbar_arrive(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_sfk_rdy[ki])));
    if (++ki == static_cast<uint32_t>(kStgK)) {
      ki = 0u;
      kph ^= 1u;
    }
  }
}

__device__ __forceinline__ void issue_staged_pair(uint32_t sv, const uint8_t* v0, const uint8_t* v1, uint32_t vf) {
  bulk_g2s(sv, v0, 4608u, vf);
  bulk_g2s(sv + 4864u, v1, 4608u, vf);
}

template <typename SmemT, int kStgV>
__device__ __forceinline__ void
w13_issue_exact_v3(SmemT& sm, const uint8_t* vh, int eb, int n_ex, uint32_t& vi, uint32_t& vph) {
  const int n_ep = (n_ex + 3) >> 2;
#pragma unroll 1
  for (int ep = 0; ep < n_ep; ++ep) {
#pragma unroll
    for (int h2 = 0; h2 < 2; ++h2) {
      const int i0 = 4 * ep + 2 * h2;
      const int b0 = (i0 < n_ex) ? static_cast<int>(sm.sExBlk[eb][i0]) : static_cast<int>(sm.sExBlk[eb][4 * ep]);
      const int b1 = (i0 + 1 < n_ex) ? static_cast<int>(sm.sExBlk[eb][i0 + 1]) : b0;
      mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_ve[vi])), vph);
      const uint32_t sv = static_cast<uint32_t>(__cvta_generic_to_shared(sm.sV[vi]));
      const uint32_t vf = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_vf[vi]));
      mbar_expect_tx(vf, 9216u);
      issue_staged_pair(sv, vh + static_cast<size_t>(b0) * 4608, vh + static_cast<size_t>(b1) * 4608, vf);
      if (++vi == static_cast<uint32_t>(kStgV)) {
        vi = 0u;
        vph ^= 1u;
      }
    }
  }
}

template <typename SmemT, int kStgK>
__device__ __forceinline__ void w14_run_exact_v3(
    SmemT& sm,
    uint32_t tbase,
    uint32_t sq,
    int n_ex,
    uint32_t& ki,
    uint32_t& kph,
    uint32_t& se_ph,
    uint32_t& sfk_ph,
    int& s_busy) {
  const int n_ep = (n_ex + 3) >> 2;
#pragma unroll 1
  for (int ep = 0; ep < n_ep; ++ep) {
    const uint32_t sk = static_cast<uint32_t>(__cvta_generic_to_shared(sm.sK[ki]));
    mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_sfk_rdy[ki])), (sfk_ph >> ki) & 1u);
    sfk_ph ^= (1u << ki);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    tcgen05_cp_sf_1kb(sk + 16384u, tbase + 464u);
    tcgen05_cp_sf_1kb(sk + 17408u, tbase + 472u);
    mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_kf[ki])), kph);
    if (s_busy) {
      mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_se)), se_ph);
      se_ph ^= 1u;
    }
    s_busy = 1;
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    mma_qk4_m128n256k128(tbase, tbase + 456u, tbase + 464u, sq, sk);
    tcgen05_commit(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_sf)));
    tcgen05_commit(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_ke[ki])));
    if (++ki == static_cast<uint32_t>(kStgK)) {
      ki = 0u;
      kph ^= 1u;
    }
  }
}

template <typename SmemT>
__device__ __forceinline__ void wg_run_exact_v3(
    SmemT& sm,
    uint32_t tbase,
    int st,
    int row,
    int lw,
    int tail_slot,
    int n_ex,
    int tail_len64,
    float sl2,
    float& basis,
    uint32_t& sf_ph,
    uint32_t& pe_ph,
    uint32_t& br_ph,
    uint32_t& apx_ph) {
#pragma unroll
  for (int j = 0; j < 3; j += 2) {
    const int slot = n_ex + st + j;
    if (slot < ((n_ex + 3) & ~3)) sm.sApxEx[slot][row] = __float2bfloat16_rn(-1.e20f);
  }
  mbar_arrive(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_apx_rdy)));
  mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_apx_rdy)), apx_ph);
  apx_ph ^= 1u;

  const uint32_t row_tmem = __shfl_sync(0xffffffffu, static_cast<uint32_t>(row) << 16, 0);
  const uint32_t s_col = tbase + (st == 0 ? 0u : 128u);
  const uint32_t p_col = tbase + (st == 0 ? 256u : 272u);
  const uint32_t sfa_col = tbase + (st == 0 ? 496u : 504u) + static_cast<uint32_t>(lw);
  const uint32_t mb_sf = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_sf));
  const uint32_t mb_se = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_se));
  const uint32_t mb_pf = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_pf[st]));
  const uint32_t mb_pe = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_pe[0]));
  const uint32_t addr_s_col = __reduce_or_sync(0xffffffffu, s_col + row_tmem);
  const uint32_t addr_p_col = __reduce_or_sync(0xffffffffu, p_col + row_tmem);
  const uint32_t addr_sfa_col = __reduce_or_sync(0xffffffffu, sfa_col + row_tmem);
  const int n_ep = (n_ex + 3) >> 2;
  float sL[64];
  float sR[64];
  float peak16[8];
  auto acquire_scores = [&](int next, unsigned completed) {
    const int iL = 4 * next + st * 2;
    if (!completed) mbar_wait(mb_sf, sf_ph);
    sf_ph ^= 1u;
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    if (__builtin_expect((tail_slot & ~1) == iL, 0)) {
      const uint32_t col = addr_s_col + static_cast<uint32_t>(tail_slot & 1) * 64u;
#pragma unroll 1
      for (int k = tail_len64; k < 64; ++k)
        tmem_st1_f(col + static_cast<uint32_t>(k), -INFINITY);
      asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    }
    tmem_ld32_raw(addr_s_col + 0u, &sL[0]);
  };
  if (n_ep) acquire_scores(0, 0u);
#pragma unroll 1
  for (int ep = 0; ep < n_ep; ++ep) {
    const int iL = 4 * ep + st * 2 + 0;
    const int iR = 4 * ep + st * 2 + 1;
    const float apx_L = __bfloat162float(sm.sApxEx[iL][row]);
    const float apx_R = __bfloat162float(sm.sApxEx[iR][row]);
    tmem_ld32_raw(addr_s_col + 32u, &sL[32]);
    tmem_ld32_raw(addr_s_col + 64u, &sR[0]);
    tmem_ld32_raw(addr_s_col + 96u, &sR[32]);
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    // Release TMEM S before FMNMX3 reductions so W14 overlaps the next QK MMA.
    mbar_arrive(mb_se);
    peak16[0] = reduce_max16(&sL[0]);
    peak16[1] = reduce_max16(&sL[16]);
    peak16[2] = reduce_max16(&sL[32]);
    peak16[3] = reduce_max16(&sL[48]);
    peak16[4] = reduce_max16(&sR[0]);
    peak16[5] = reduce_max16(&sR[16]);
    peak16[6] = reduce_max16(&sR[32]);
    peak16[7] = reduce_max16(&sR[48]);
    float shift;
    float units[8];
    uint32_t pw[16];
    const uint64_t code_scale = static_cast<uint64_t>(__float_as_uint(sl2 * (1.700000f / 512.f))) * 0x100000001ull;
    const float2 pre0 = t16_muladd(make_float2(peak16[0], peak16[1]), sl2, make_float2(apx_L, apx_L));
    const float2 pre1 = t16_muladd(make_float2(peak16[2], peak16[3]), sl2, make_float2(apx_L, apx_L));
    const float2 pre2 = t16_muladd(make_float2(peak16[4], peak16[5]), sl2, make_float2(apx_R, apx_R));
    const float2 pre3 = t16_muladd(make_float2(peak16[6], peak16[7]), sl2, make_float2(apx_R, apx_R));
    {
      const float m0 = fmaxf(pre0.x, pre0.y);
      const float m1 = fmaxf(pre1.x, pre1.y);
      const float mL = fmaxf(m0, m1);
      const float m2 = fmaxf(pre2.x, pre2.y);
      const float m3 = fmaxf(pre3.x, pre3.y);
      const float mR = fmaxf(m2, m3);
      const float mine = __fadd_ru(__fsub_rn(fmaxf(mL, mR), basis), 8388596.f);
      sm.sPairMax[br_ph ^ (ep & 1)][st][row] = mine;
      asm volatile("barrier.cta.sync 5, 256;" ::: "memory");
      shift = fmaxf(8388608.f, fmaxf(mine, sm.sPairMax[br_ph ^ (ep & 1)][1 - st][row])) - 8388608.f;
      basis += shift;
    }
    const float row_n = fmaf(basis, -0.03125f, 52.320300f / 256.f);
    const float row_c = fmaf(basis, -1.700000f / 512.f, 18.06806375f / 512.f);
    auto ready = [](uint32_t a, uint32_t p) {
      unsigned yes;
      asm volatile(
          "{ .reg .pred ok; "
          "mbarrier.test_wait.parity.acquire.cta.shared::cta.b64 ok,[%1],%2; "
          "selp.u32 %0, 1, 0, ok; }"
          : "=r"(yes)
          : "r"(a), "r"(p)
          : "memory");
      return yes;
    };
    {
      const float2 delta = make_float2(apx_L, apx_L);
      const float2 t = t16_muladd(pre0, 0.03125f, make_float2(row_n, row_n));
      const float2 cd = grid_pair(t, units[0], units[1]);
      const float2 offsets = t16_muladd(cd, -0.10625000f, make_float2(row_c, row_c));
      const float2 b = t16_muladd(delta, 1.700000f / 512.f, offsets);
      const uint64_t even = t16_broadcast(b.x);
      const uint64_t odd = t16_broadcast(b.y);
      pw[0] = e4b_word8_u8(sL[0], sL[1], sL[2], sL[3], sL[4], sL[5], sL[6], sL[7], code_scale, even);
      pw[1] = e4b_word8_u8(sL[8], sL[9], sL[10], sL[11], sL[12], sL[13], sL[14], sL[15], code_scale, even);
      pw[2] = e4b_word8_u8(sL[16], sL[17], sL[18], sL[19], sL[20], sL[21], sL[22], sL[23], code_scale, odd);
      pw[3] = e4b_word8_u8(sL[24], sL[25], sL[26], sL[27], sL[28], sL[29], sL[30], sL[31], code_scale, odd);
    }
    const unsigned got_s = ready(mb_sf, sf_ph);
    {
      const float2 delta = make_float2(apx_L, apx_L);
      const float2 t = t16_muladd(pre1, 0.03125f, make_float2(row_n, row_n));
      const float2 cd = grid_pair(t, units[2], units[3]);
      const float2 offsets = t16_muladd(cd, -0.10625000f, make_float2(row_c, row_c));
      const float2 b = t16_muladd(delta, 1.700000f / 512.f, offsets);
      const uint64_t even = t16_broadcast(b.x);
      const uint64_t odd = t16_broadcast(b.y);
      pw[4] = e4b_word8_u8(sL[32], sL[33], sL[34], sL[35], sL[36], sL[37], sL[38], sL[39], code_scale, even);
      pw[5] = e4b_word8_u8(sL[40], sL[41], sL[42], sL[43], sL[44], sL[45], sL[46], sL[47], code_scale, even);
      pw[6] = e4b_word8_u8(sL[48], sL[49], sL[50], sL[51], sL[52], sL[53], sL[54], sL[55], code_scale, odd);
      pw[7] = e4b_word8_u8(sL[56], sL[57], sL[58], sL[59], sL[60], sL[61], sL[62], sL[63], code_scale, odd);
    }
    {
      const float2 delta = make_float2(apx_R, apx_R);
      const float2 t = t16_muladd(pre2, 0.03125f, make_float2(row_n, row_n));
      const float2 cd = grid_pair(t, units[4], units[5]);
      const float2 offsets = t16_muladd(cd, -0.10625000f, make_float2(row_c, row_c));
      const float2 b = t16_muladd(delta, 1.700000f / 512.f, offsets);
      const uint64_t even = t16_broadcast(b.x);
      const uint64_t odd = t16_broadcast(b.y);
      pw[8] = e4b_word8_u8(sR[0], sR[1], sR[2], sR[3], sR[4], sR[5], sR[6], sR[7], code_scale, even);
      pw[9] = e4b_word8_u8(sR[8], sR[9], sR[10], sR[11], sR[12], sR[13], sR[14], sR[15], code_scale, even);
      pw[10] = e4b_word8_u8(sR[16], sR[17], sR[18], sR[19], sR[20], sR[21], sR[22], sR[23], code_scale, odd);
      pw[11] = e4b_word8_u8(sR[24], sR[25], sR[26], sR[27], sR[28], sR[29], sR[30], sR[31], code_scale, odd);
    }
    {
      const float2 delta = make_float2(apx_R, apx_R);
      const float2 t = t16_muladd(pre3, 0.03125f, make_float2(row_n, row_n));
      const float2 cd = grid_pair(t, units[6], units[7]);
      const float2 offsets = t16_muladd(cd, -0.10625000f, make_float2(row_c, row_c));
      const float2 b = t16_muladd(delta, 1.700000f / 512.f, offsets);
      const uint64_t even = t16_broadcast(b.x);
      const uint64_t odd = t16_broadcast(b.y);
      pw[12] = e4b_word8_u8(sR[32], sR[33], sR[34], sR[35], sR[36], sR[37], sR[38], sR[39], code_scale, even);
      pw[13] = e4b_word8_u8(sR[40], sR[41], sR[42], sR[43], sR[44], sR[45], sR[46], sR[47], code_scale, even);
      if (ep + 1 < n_ep) acquire_scores(ep + 1, got_s);
      pw[14] = e4b_word8_u8(sR[48], sR[49], sR[50], sR[51], sR[52], sR[53], sR[54], sR[55], code_scale, odd);
      pw[15] = e4b_word8_u8(sR[56], sR[57], sR[58], sR[59], sR[60], sR[61], sR[62], sR[63], code_scale, odd);
    }
    const uint32_t sbL4 = t16_scale4(units[0], units[1], units[2], units[3]);
    const uint32_t sbR4 = t16_scale4(units[4], units[5], units[6], units[7]);
    mbar_wait(mb_pe, pe_ph);
    pe_ph ^= 1u;
    const bool changes = __any_sync(0xffffffffu, shift > 0.f);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    tmem_st1(addr_sfa_col, sbL4);
    tmem_st1(addr_sfa_col + 4u, sbR4);
    tmem_st16(addr_p_col, pw);
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    if (changes) {
      const float factor = exp2f(-shift);
      const uint32_t o = tbase + row_tmem + 288u + static_cast<uint32_t>(st) * 64u;
#pragma unroll 1
      for (int j = 0; j < 64; j += 16) {
        float x[16];
        tmem_ld16(o + j, x);
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
        for (int k = 0; k < 16; ++k)
          x[k] *= factor;
        tmem_st16_f(o + j, x);
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
      }
      float l = 0.f;
      if (st == 0) l = tmem_ld1(tbase + row_tmem + 432u);
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
      if (st == 0) tmem_st1_f(tbase + row_tmem + 432u, l * factor);
      asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    mbar_arrive(mb_pf);
  }
  asm volatile("barrier.cta.sync 5, 256;" ::: "memory");
}

template <bool kDumpState>
__global__ void __launch_bounds__(512, 1) f4_sol_aas_true512_kernel(
    const uint8_t* __restrict__ Q4_PACK,
    const uint8_t* __restrict__ K64_DATA,
    const uint8_t* __restrict__ SFK64,
    const uint8_t* __restrict__ V64T_PACK,
    const uint8_t* __restrict__ KC256,
    const uint8_t* __restrict__ VC4T,
    const float* __restrict__ Q8_MU,
    __nv_bfloat16* __restrict__ O_OUT,
    uint32_t* __restrict__ STATE_WORDS,
    float* __restrict__ STATE_BASIS,
    float* __restrict__ STATE_DENOM,
    int32_t* __restrict__ CTR,
    int T_q,
    int T_k,
    int H,
    int NQ,
    int NB64,
    int NB256,
    int NB_A256,
    int NB_A128,
    int sink_blks64,
    float z_tau) {
  constexpr float sl2 = 0x1.0527dcp-9f;
  constexpr int kStgK = 5;
  constexpr int kStgV = 4;
  constexpr int kMaxEx = 256;
  using SmemT = SmemTrueV3<kStgK, kStgV, kMaxEx>;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  auto& sm = *reinterpret_cast<SmemT*>(smem_raw);

  const int tid = static_cast<int>(threadIdx.x);
  const int wg = tid >> 7;
  const int row = tid & 127;
  const int warp = tid >> 5;
  const int lw = warp & 3;
  const int lane = tid & 31;
  const int total_tiles = H * NQ;
  const int tail_len64 = T_k - (NB64 - 1) * 64;

  if (tid < 128) sm.sSfOnes[tid] = 0x38383838u;
  // Reserve eight denominator columns once per half; V copies skip this range.
  for (int z = tid; z < kStgV * 2 * 64; z += 512) {
    const int dst = 4608 + ((z >> 6) & 1) * 4864;
    reinterpret_cast<uint32_t*>(sm.sV[z >> 7] + dst)[z & 63] = 0x11111111u;
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  if (tid == 0) {
    for (int i = 0; i < 2; ++i) {
      mbar_init(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_qf[i])), 1);
      mbar_init(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_qe[i])), 1);
      mbar_init(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_trdy[i])), 1);
      mbar_init(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_tfree[i])), 6);
      mbar_init(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_pf[i])), 128);
      mbar_init(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_pe[i])), i ? 1 : 2);
    }
    mbar_init(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_rt)), 1);
    mbar_init(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_rt_done)), 256);
    for (int i = 0; i < kStgK; ++i) {
      mbar_init(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_kf[i])), 1);
      mbar_init(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_ke[i])), 1);
      mbar_init(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_sfk_rdy[i])), 32);
    }
    for (int i = 0; i < kStgV; ++i) {
      mbar_init(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_vf[i])), 1);
      mbar_init(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_ve[i])), 1);
    }
    mbar_init(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_sf)), 1);
    mbar_init(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_se)), 256);
    mbar_init(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_br)), 256);
    mbar_init(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_apx_rdy)), 256);
    for (int i = 0; i < 8; ++i) {
      mbar_init(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_route_rdy[i])), 128);
    }
    for (int i = 0; i < 2; ++i) {
      mbar_init(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_b_wg[i])), 256);
      mbar_init(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_b_w13[i])), 1);
    }
    mbar_init(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_odone)), 1);
    mbar_init(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_ofree)), 128);
  }
  __syncthreads();
  if (warp == 12) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" ::"r"(
                     static_cast<uint32_t>(__cvta_generic_to_shared(&sm.tbase)))
                 : "memory");
  }
  __syncthreads();
  const uint32_t tbase = sm.tbase;

  // WG3 (56 regs): W12 Q/KC/K TMA, W13 VC4T/V TMA, W14 QK4+Router MMA, W15 PV4+L4 MMA.
  if (wg == 3) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 56;");
    if (warp == 12) {
      uint32_t ph = 0x2Fu;
      uint32_t ki = 0u;
#pragma unroll 1
      for (int ti = 0;; ++ti) {
        const int tb = ti & 1;
        int t = -1;
        if (lane == 0) {
          mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_tfree[tb])), (ph >> tb) & 1u);
          const int idx = atomicAdd(&CTR[0], 1);
          t = (idx < total_tiles) ? idx : -1;
          sm.sTileId[tb] = t;
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          mbar_arrive(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_trdy[tb])));
        }
        ph ^= (1u << tb);
        t = __shfl_sync(0xffffffffu, t, 0);
        if (t < 0) break;
        if (lane == 0) {
          mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_qe[tb])), (ph >> (2 + tb)) & 1u);
          const uint32_t qf = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_qf[tb]));
          mbar_expect_tx(qf, 11264u);
          bulk_g2s(
              static_cast<uint32_t>(__cvta_generic_to_shared(sm.sQ[tb])),
              Q4_PACK + static_cast<size_t>(t) * 11264,
              11264u,
              qf);
        }
        ph ^= (1u << (2 + tb));

        const int h = t / NQ;
        const int qm = t - h * NQ;
        const int g_diag = min((2 * qm) >> 8, NB_A256 - 1);
        const uint8_t* kh = K64_DATA + static_cast<size_t>(h) * (NB256 * 4) * 4096;
        const uint8_t* sfh = SFK64 + static_cast<size_t>(h) * NB64 * 512;
        const uint8_t* kch = KC256 + static_cast<size_t>(h) * NB_A256 * 18432;

        auto issue_kc = [&](int g_id) {
          if (lane == 0) {
            mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_ke[ki])), (ph >> 5) & 1u);
            const uint32_t kf = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_kf[ki]));
            mbar_expect_tx(kf, 18432u);
            bulk_g2s(
                static_cast<uint32_t>(__cvta_generic_to_shared(sm.sK[ki])),
                kch + static_cast<size_t>(g_id) * 18432,
                18432u,
                kf);
          }
          if (++ki == static_cast<uint32_t>(kStgK)) {
            ki = 0u;
            ph ^= (1u << 5);
          }
        };
        int kc_next = min(5, NB_A256);
        for (int p = 0; p < kc_next; ++p)
          issue_kc(diag_first_id(p, g_diag));
        int n_ex_buf = 0;
        int eb = 0;
#pragma unroll 1
        for (int cg = 0; cg <= NB_A256; ++cg) {
          const bool is_end = (cg == NB_A256);
          int n_ex_g = 0;
          int n_fl = 0;
          bool do_fl = false;
          if (!is_end) {
            const uint32_t rr4 = (ph >> 16) & 15u;
            const uint32_t rri = rr4 & 7u;
            uint32_t rm = 0u;
            if (lane == 0) {
              mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_route_rdy[rri])), rr4 >> 3);
              rm = sm.sRouteMeta[rri];
            }
            rm = __shfl_sync(0xffffffffu, rm, 0);
            ph = (ph & ~(15u << 16)) | (((rr4 + 1u) & 15u) << 16);
            n_ex_g = static_cast<int>(rm & 0x1FFu);
            if (__builtin_expect((rm & 0x200u) != 0u, 0)) {
              do_fl = true;
              n_fl = static_cast<int>((rm >> 10) & 0x1FFu);
            }
          } else if (n_ex_buf > 0) {
            do_fl = true;
            n_fl = n_ex_buf;
          }
          if (do_fl) {
            uint32_t kph_l = (ph >> 5) & 1u;
            w12_issue_exact_v3<SmemT, kStgK>(sm, kh, sfh, lane, eb, n_fl, ki, kph_l);
            ph = (ph & ~(1u << 5)) | (kph_l << 5);
            eb ^= 1;
            n_ex_buf = 0;
            if (!is_end) {
              kc_next = min(cg + 1 + 5, NB_A256);
              for (int p = cg; p < kc_next; ++p)
                issue_kc(diag_first_id(p, g_diag));
            }
          } else if (!is_end) {
            if (kc_next < NB_A256) issue_kc(diag_first_id(kc_next++, g_diag));
          }
          if (is_end) break;
          n_ex_buf += n_ex_g;
        }
      }
    } else if (warp == 13 && lane == 0) {
      uint32_t ph = (1u << 3);
      uint32_t vi = 0u;
#pragma unroll 1
      for (int ti = 0;; ++ti) {
        const int tb = ti & 1;
        mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_trdy[tb])), (ph >> tb) & 1u);
        ph ^= (1u << tb);
        const int t = sm.sTileId[tb];
        mbar_arrive(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_tfree[tb])));
        if (t < 0) break;
        const int h = t / NQ;
        const int qm = t - h * NQ;
        const int g_diag = min((2 * qm) >> 8, NB_A256 - 1);
        const uint8_t* vh = V64T_PACK + static_cast<size_t>(h) * (NB256 * 4) * 4608;
        const uint8_t* vch = VC4T + static_cast<size_t>(h) * NB_A128 * 9216;

        auto issue_vc2 = [&](int g_id) {
#pragma unroll
          for (int h2 = 0; h2 < 2; ++h2) {
            const int g128 = min(2 * g_id + h2, NB_A128 - 1);
            mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_ve[vi])), (ph >> 3) & 1u);
            const uint32_t vf = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_vf[vi]));
            mbar_expect_tx(vf, 9216u);
            const uint8_t* src = vch + static_cast<size_t>(g128) * 9216;
            issue_staged_pair(static_cast<uint32_t>(__cvta_generic_to_shared(sm.sV[vi])), src, src + 4608, vf);
            if (++vi == static_cast<uint32_t>(kStgV)) {
              vi = 0u;
              ph ^= (1u << 3);
            }
          }
        };
        int vc_next = min(2, NB_A256);
        for (int p = 0; p < vc_next; ++p)
          issue_vc2(diag_first_id(p, g_diag));
        int n_ex_buf = 0;
        int eb = 0;
#pragma unroll 1
        for (int cg = 0; cg <= NB_A256; ++cg) {
          const bool is_end = (cg == NB_A256);
          int n_ex_g = 0;
          int n_fl = 0;
          bool do_fl = false;
          if (!is_end) {
            const uint32_t rr4 = (ph >> 16) & 15u;
            const uint32_t rri = rr4 & 7u;
            mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_route_rdy[rri])), rr4 >> 3);
            const uint32_t rm = sm.sRouteMeta[rri];
            ph = (ph & ~(15u << 16)) | (((rr4 + 1u) & 15u) << 16);
            n_ex_g = static_cast<int>(rm & 0x1FFu);
            if (__builtin_expect((rm & 0x200u) != 0u, 0)) {
              do_fl = true;
              n_fl = static_cast<int>((rm >> 10) & 0x1FFu);
            }
          } else if (n_ex_buf > 0) {
            do_fl = true;
            n_fl = n_ex_buf;
          }
          if (do_fl) {
            uint32_t vph_l = (ph >> 3) & 1u;
            w13_issue_exact_v3<SmemT, kStgV>(sm, vh, eb, n_fl, vi, vph_l);
            ph = (ph & ~(1u << 3)) | (vph_l << 3);
            mbar_arrive(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_b_w13[eb])));
            eb ^= 1;
            n_ex_buf = 0;
            if (!is_end) {
              vc_next = min(cg + 2, NB_A256);
              for (int p = cg; p < vc_next; ++p)
                issue_vc2(diag_first_id(p, g_diag));
            }
          } else if (!is_end) {
            if (vc_next < NB_A256) issue_vc2(diag_first_id(vc_next++, g_diag));
          }
          if (is_end) break;
          n_ex_buf += n_ex_g;
        }
      }
    } else if (warp == 14) {
      uint32_t ph = 0u;
      uint32_t ki = 0u;
      uint32_t sfk_ph = 0u;
#pragma unroll 1
      for (int ti = 0;; ++ti) {
        const int tb = ti & 1;
        mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_trdy[tb])), (ph >> tb) & 1u);
        ph ^= (1u << tb);
        const int t = sm.sTileId[tb];
        __syncwarp();
        if (lane == 0) mbar_arrive(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_tfree[tb])));
        if (t < 0) break;
        mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_qf[tb])), (ph >> (2 + tb)) & 1u);
        ph ^= (1u << (2 + tb));
        const uint32_t sq = static_cast<uint32_t>(__cvta_generic_to_shared(sm.sQ[tb]));
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        tcgen05_cp_sf_1kb(sq + 10240u, tbase + 488u);

        int n_ex_buf = 0;
        int next_batch = 0;
        int kc_next = min(5, NB_A256);
#pragma unroll 1
        for (int cg = 0; cg <= NB_A256; ++cg) {
          const bool is_end = (cg == NB_A256);
          int n_ex_g = 0;
          int n_fl = 0;
          bool do_fl = false;
          if (!is_end) {
            if (cg == next_batch) {
              next_batch += 5;
              if (ph & (1u << 11)) {
                mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_se)), (ph >> 6) & 1u);
                ph ^= (1u << 6) | (1u << 11);
              }
#pragma unroll 1
              for (int j = 0; j < min(5, NB_A256 - cg); ++j) {
                const uint32_t pos = ki + j;
                const uint32_t slot = pos >= kStgK ? pos - kStgK : pos;
                const uint32_t kp = ((ph >> 5) & 1u) ^ static_cast<uint32_t>(pos >= kStgK);
                mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_kf[slot])), kp);
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                const uint32_t kc = static_cast<uint32_t>(__cvta_generic_to_shared(sm.sK[slot]));
                tcgen05_cp_sf_1kb(kc + 16384u, tbase + 464u);
                tcgen05_cp_sf_1kb(kc + 17408u, tbase + 472u);
                mma_qk4_m128n16k128(tbase + j * 32, tbase + 464u, tbase + 488u, kc, sq + 9216u);
                mma_qk4_m128n16k128(tbase + j * 32 + 16, tbase + 468u, tbase + 488u, kc + 8192u, sq + 9216u);
              }
              tcgen05_commit(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_rt)));
              if (cg == 0) {
                tcgen05_cp_sf_1kb(sq + 8192u, tbase + 456u);
                const uint32_t first_kc = static_cast<uint32_t>(__cvta_generic_to_shared(sm.sK[ki]));
                tcgen05_cp_sf_1kb(first_kc + 16384u, tbase + 464u);
                tcgen05_cp_sf_1kb(first_kc + 17408u, tbase + 472u);
              }
              mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_rt_done)), (ph >> 7) & 1u);
              ph ^= 1u << 7;
            }
            const uint32_t rr4 = (ph >> 16) & 15u;
            const uint32_t rri = rr4 & 7u;
            mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_route_rdy[rri])), rr4 >> 3);
            const uint32_t rm = sm.sRouteMeta[rri];
            ph = (ph & ~(15u << 16)) | (((rr4 + 1u) & 15u) << 16);
            n_ex_g = static_cast<int>(rm & 0x1FFu);
            if ((rm & 0x200u) == 0u) {
              if (kc_next < NB_A256) ++kc_next;
            } else {
              do_fl = true;
              n_fl = static_cast<int>((rm >> 10) & 0x1FFu);
              for (int p = cg; p < kc_next; ++p) {
                mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_kf[ki])), (ph >> 5) & 1u);
                tcgen05_commit(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_ke[ki])));
                if (++ki == static_cast<uint32_t>(kStgK)) {
                  ki = 0u;
                  ph ^= (1u << 5);
                }
              }
            }
          } else if (n_ex_buf > 0) {
            do_fl = true;
            n_fl = n_ex_buf;
          }
          if (do_fl) {
            uint32_t kph_l = (ph >> 5) & 1u;
            uint32_t se_l = (ph >> 6) & 1u;
            int sb_l = (ph >> 11) & 1;
            w14_run_exact_v3<SmemT, kStgK>(sm, tbase, sq, n_fl, ki, kph_l, se_l, sfk_ph, sb_l);
            ph = (ph & ~((1u << 5) | (1u << 6) | (1u << 11))) | (kph_l << 5) | (se_l << 6) |
                 (static_cast<uint32_t>(sb_l) << 11);
            n_ex_buf = 0;
            if (!is_end) kc_next = min(cg + 1 + 5, NB_A256);
          }
          if (is_end) break;
          const uint32_t skc = static_cast<uint32_t>(__cvta_generic_to_shared(sm.sK[ki]));
          if (cg != 0) {
            mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_kf[ki])), (ph >> 5) & 1u);
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            tcgen05_cp_sf_1kb(skc + 16384u, tbase + 464u);
            tcgen05_cp_sf_1kb(skc + 17408u, tbase + 472u);
          }
          if (ph & (1u << 11)) {
            mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_se)), (ph >> 6) & 1u);
            ph ^= (1u << 6);
            ph &= ~(1u << 11);
          }
          asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
          mma_qk4_m128n256k128(tbase, tbase + 456u, tbase + 464u, sq, skc);
          ph |= (1u << 11);
          tcgen05_commit(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_sf)));
          tcgen05_commit(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_ke[ki])));
          if (++ki == static_cast<uint32_t>(kStgK)) {
            ki = 0u;
            ph ^= (1u << 5);
          }
          n_ex_buf += n_ex_g;
        }
        if (ph & (1u << 11)) {
          mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_se)), (ph >> 6) & 1u);
          ph ^= (1u << 6);
          ph &= ~(1u << 11);
        }
        tcgen05_commit(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_qe[tb])));
      }
    } else if (warp == 15) {
      uint32_t ph = (1u << 8);
      uint32_t vi = 0u;
      const uint32_t sfo = static_cast<uint32_t>(__cvta_generic_to_shared(sm.sSfOnes));
      tcgen05_cp_sf_512b(sfo, tbase + 452u);
      tcgen05_cp_sf_512b(sfo, tbase + 484u);
#pragma unroll 1
      for (int ti = 0;; ++ti) {
        const int tb = ti & 1;
        mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_trdy[tb])), (ph >> tb) & 1u);
        ph ^= (1u << tb);
        const int t = sm.sTileId[tb];
        __syncwarp();
        if (lane == 0) mbar_arrive(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_tfree[tb])));
        if (t < 0) break;
        mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_ofree)), (ph >> 8) & 1u);
        ph ^= (1u << 8);
        int acc = 0;
        auto run_pv4_steps = [&](int n_steps) {
#pragma unroll 1
          for (int ep = 0; ep < n_steps; ++ep) {
            {
              const uint32_t sv = static_cast<uint32_t>(__cvta_generic_to_shared(sm.sV[vi]));
              mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_vf[vi])), (ph >> 3) & 1u);
              mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_pf[0])), (ph >> 6) & 1u);
              ph ^= (1u << 6);
              mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_pf[1])), (ph >> 7) & 1u);
              ph ^= (1u << 7);
              asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
              tcgen05_cp_sf_512b(sv + 4096u, tbase + 448u);
              tcgen05_cp_sf_512b(sv + 8960u, tbase + 480u);
              mma_pv_staged(tbase + 288u, tbase + 256u, sv, tbase + 496u, tbase + 448u, acc);
              acc = 1;
              tcgen05_commit(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_pe[0])));
              tcgen05_commit(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_ve[vi])));
              if (++vi == static_cast<uint32_t>(kStgV)) {
                vi = 0u;
                ph ^= (1u << 3);
              }
            }
            {
              const uint32_t sv = static_cast<uint32_t>(__cvta_generic_to_shared(sm.sV[vi]));
              mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_vf[vi])), (ph >> 3) & 1u);
              asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
              tcgen05_cp_sf_512b(sv + 4096u, tbase + 448u);
              tcgen05_cp_sf_512b(sv + 8960u, tbase + 480u);
              mma_pv_staged(tbase + 288u, tbase + 272u, sv, tbase + 504u, tbase + 448u, 1);
              tcgen05_commit(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_pe[0])));
              tcgen05_commit(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_ve[vi])));
              if (++vi == static_cast<uint32_t>(kStgV)) {
                vi = 0u;
                ph ^= (1u << 3);
              }
            }
          }
        };
        int n_ex_buf = 0;
        int vc_next = min(2, NB_A256);
#pragma unroll 1
        for (int cg = 0; cg <= NB_A256; ++cg) {
          const bool is_end = (cg == NB_A256);
          int n_ex_g = 0;
          int n_fl = 0;
          bool do_fl = false;
          if (!is_end) {
            const uint32_t rr4 = (ph >> 16) & 15u;
            const uint32_t rri = rr4 & 7u;
            mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_route_rdy[rri])), rr4 >> 3);
            const uint32_t rm = sm.sRouteMeta[rri];
            ph = (ph & ~(15u << 16)) | (((rr4 + 1u) & 15u) << 16);
            n_ex_g = static_cast<int>(rm & 0x1FFu);
            if (__builtin_expect((rm & 0x200u) != 0u, 0)) {
              do_fl = true;
              n_fl = static_cast<int>((rm >> 10) & 0x1FFu);
            }
          } else if (n_ex_buf > 0) {
            do_fl = true;
            n_fl = n_ex_buf;
          }
          if (do_fl) {
            if (!is_end) {
              for (int p = cg; p < vc_next; ++p) {
#pragma unroll
                for (int h2 = 0; h2 < 2; ++h2) {
                  mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_vf[vi])), (ph >> 3) & 1u);
                  tcgen05_commit(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_ve[vi])));
                  if (++vi == static_cast<uint32_t>(kStgV)) {
                    vi = 0u;
                    ph ^= (1u << 3);
                  }
                }
              }
            }
            run_pv4_steps((n_fl + 3) >> 2);
            n_ex_buf = 0;
            if (!is_end) vc_next = min(cg + 2, NB_A256);
          } else if (!is_end) {
            if (vc_next < NB_A256) ++vc_next;
          }
          if (is_end) break;
          run_pv4_steps(1);
          n_ex_buf += n_ex_g;
        }
        tcgen05_commit(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_odone)));
      }
    }
  }
  // WG2 (128t, 72 regs): Linear Router Compaction + Async Epilogue.
  else if (wg == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 72;");
    const uint32_t row_tmem = __shfl_sync(0xffffffffu, static_cast<uint32_t>(row) << 16, 0);
    uint32_t ph = 0u;
#pragma unroll 1
    for (int ti = 0;; ++ti) {
      const int tb = ti & 1;
      mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_trdy[tb])), (ph >> tb) & 1u);
      ph ^= (1u << tb);
      const int t = sm.sTileId[tb];
      asm volatile("barrier.cta.sync 4, 128;" ::: "memory");
      if (row == 0) mbar_arrive(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_tfree[tb])));
      if (t < 0) break;
      const int h = t / NQ;
      const int qm = t - h * NQ;
      const int q_pos = qm * 128 + row;
      const int g_diag = min((2 * qm) >> 8, NB_A256 - 1);

      int n_ex_buf = 0;
      int eb = 0;
      int next_batch = 0;
#pragma unroll 1
      for (int cg = 0; cg < NB_A256; ++cg) {
        const int g = diag_first_id(cg, g_diag);
        const uint32_t rr4 = (ph >> 16) & 15u;
        const uint32_t rri = rr4 & 7u;
        const uint32_t rb = rri;
        ph = (ph & ~(15u << 16)) | (((rr4 + 1u) & 15u) << 16);
        if (cg == next_batch) {
          next_batch += 5;
          mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_rt_done)), (ph >> 2) & 1u);
          ph ^= 1u << 2;
        }
        const int blk0 = g * 256 + row;
        const int blk1 = blk0 + 128;
        const bool val0 = blk0 < NB64;
        const bool val1 = blk1 < NB64;
        const bool hit0 = (sm.sBits[cg + 5 - next_batch][0][lw] >> lane) & 1u;
        const bool hit1 = (sm.sBits[cg + 5 - next_batch][1][lw] >> lane) & 1u;
        const uint32_t bm0 = __ballot_sync(0xffffffffu, hit0);
        const uint32_t km0 = __ballot_sync(0xffffffffu, val0 && !hit0);
        const uint32_t bm1 = __ballot_sync(0xffffffffu, hit1);
        const uint32_t km1 = __ballot_sync(0xffffffffu, val1 && !hit1);
        if constexpr (kDumpState) {
          if (lane == 0) {
            const int stride = (NB64 + 31) >> 5;
            uint32_t* words = STATE_WORDS + static_cast<size_t>(t) * stride;
            if (g * 8 + lw < stride) words[g * 8 + lw] = bm0;
            if (g * 8 + 4 + lw < stride) words[g * 8 + 4 + lw] = bm1;
          }
        }
        int r0 = __popc(bm0 & ((1u << lane) - 1u));
        int r1 = __popc(bm1 & ((1u << lane) - 1u));
        if (lane < 4) {
          sm.sKeepNib[rb][0][lw * 4 + lane] = bit8_to_nibblemask((km0 >> (lane * 8)) & 0xFFu);
          sm.sKeepNib[rb][1][lw * 4 + lane] = bit8_to_nibblemask((km1 >> (lane * 8)) & 0xFFu);
        }
        if (lane == 0) {
          sm.sWcnt[0][lw] = __popc(bm0);
          sm.sWcnt[1][lw] = __popc(bm1);
        }
        asm volatile("barrier.cta.sync 4, 128;" ::: "memory");
        int wpre0 = 0;
        int wpre1 = 0;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          if (w < lw) {
            wpre0 += sm.sWcnt[0][w];
            wpre1 += sm.sWcnt[1][w];
          }
        }
        const int n_h0 = sm.sWcnt[0][0] + sm.sWcnt[0][1] + sm.sWcnt[0][2] + sm.sWcnt[0][3];
        const int n_h1 = sm.sWcnt[1][0] + sm.sWcnt[1][1] + sm.sWcnt[1][2] + sm.sWcnt[1][3];
        r0 += wpre0;
        r1 += wpre1;
        const int n_ex_g = n_h0 + n_h1;
        const int do_fl = (n_ex_buf > 0 && n_ex_buf + n_ex_g > 256) ? 1 : 0;
        const int dst_eb = do_fl ? (eb ^ 1) : eb;
        const int dst_off = do_fl ? 0 : n_ex_buf;
        if (row == 0) {
          sm.sExHalfCnt[rb][0] = n_h0;
          sm.sExHalfCnt[rb][1] = n_h1;
          sm.sRouteMeta[rri] = static_cast<uint32_t>(n_ex_g) | (static_cast<uint32_t>(do_fl) << 9) |
                               (static_cast<uint32_t>(n_ex_buf) << 10);
        }
        if (hit0) {
          sm.sExCol[rb][0][r0] = static_cast<uint8_t>(row);
          sm.sExBlk[dst_eb][dst_off + r0] = static_cast<uint32_t>(blk0);
        }
        if (hit1) {
          sm.sExCol[rb][1][r1] = static_cast<uint8_t>(row);
          sm.sExBlk[dst_eb][dst_off + n_h0 + r1] = static_cast<uint32_t>(blk1);
        }
        asm volatile("barrier.cta.sync 4, 128;" ::: "memory");
        const int end = dst_off + n_ex_g;
        const int pad = (-end) & 3;
        if (row < pad) sm.sExBlk[dst_eb][end + row] = sm.sExBlk[dst_eb][end & ~3];
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        mbar_arrive(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_route_rdy[rri])));
        if (do_fl) {
          mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_b_wg[eb])), (ph >> (4 + eb)) & 1u);
          ph ^= (1u << (4 + eb));
          mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_b_w13[eb])), (ph >> (6 + eb)) & 1u);
          ph ^= (1u << (6 + eb));
          eb ^= 1;
          n_ex_buf = 0;
        }
        n_ex_buf += n_ex_g;
      }
      if (n_ex_buf > 0) {
        mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_b_wg[eb])), (ph >> (4 + eb)) & 1u);
        ph ^= (1u << (4 + eb));
        mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_b_w13[eb])), (ph >> (6 + eb)) & 1u);
        ph ^= (1u << (6 + eb));
      }

      // Async epilogue: read O/L, release TMEM O early, then stream BF16 output to HBM.
      mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_odone)), (ph >> 3) & 1u);
      ph ^= (1u << 3);
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      const float lv = tmem_ld1(tbase + 432u + row_tmem);
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
      if constexpr (kDumpState) {
        if (q_pos < T_q) STATE_DENOM[static_cast<size_t>(h) * T_q + q_pos] = lv;
      }
      const float inv_l = (lv > 1e-20f) ? __frcp_rn(lv) : 0.0f;
      uint4* epi_row = reinterpret_cast<uint4*>(sm.sApxEx[row]);
#pragma unroll 1
      for (int c = 0; c < 4; ++c) {
        float o32[32];
        tmem_ld32_raw(tbase + 288u + row_tmem + static_cast<uint32_t>(c * 32), o32);
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(o32[8 * k + 0] * inv_l, o32[8 * k + 1] * inv_l));
          __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(o32[8 * k + 2] * inv_l, o32[8 * k + 3] * inv_l));
          __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(o32[8 * k + 4] * inv_l, o32[8 * k + 5] * inv_l));
          __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(o32[8 * k + 6] * inv_l, o32[8 * k + 7] * inv_l));
          epi_row[(c * 4 + k) ^ (row & 7)] = make_uint4(
              *reinterpret_cast<uint32_t*>(&b0),
              *reinterpret_cast<uint32_t*>(&b1),
              *reinterpret_cast<uint32_t*>(&b2),
              *reinterpret_cast<uint32_t*>(&b3));
        }
      }
      asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
      mbar_arrive(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_ofree)));
      asm volatile("barrier.cta.sync 4, 128;" ::: "memory");
      const int c16 = row & 15;
      const int r0_w = row >> 4;
#pragma unroll 4
      for (int it = 0; it < 16; ++it) {
        const int rr = it * 8 + r0_w;
        const int gp = qm * 128 + rr;
        if (gp < T_q) {
          const uint4 pk = reinterpret_cast<const uint4*>(sm.sApxEx[rr])[c16 ^ (rr & 7)];
          uint4* dst_c = reinterpret_cast<uint4*>(O_OUT + (static_cast<size_t>(gp) * H + h) * 128);
          asm volatile(
              "st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(dst_c + c16), "r"(pk.x), "r"(pk.y), "r"(pk.z), "r"(pk.w)
              : "memory");
        }
      }
    }
  }
  // WG0 & WG1 (256t, 192 regs): Per-token Sol-Exp for 4-bit Approx + Exact passes.
  else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 192;");
    const int st = wg;
    const uint32_t row_tmem = __shfl_sync(0xffffffffu, static_cast<uint32_t>(row) << 16, 0);
    const uint32_t s_col = tbase + (st == 0 ? 0u : 128u);
    const uint32_t p_col = tbase + (st == 0 ? 256u : 272u);
    const uint32_t sfa_col = tbase + (st == 0 ? 432u : 440u) + 64u + static_cast<uint32_t>(lw);
    const uint32_t mb_sf = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_sf));
    const uint32_t mb_se = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_se));
    const uint32_t mb_pf = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_pf[st]));
    const uint32_t mb_pe = static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_pe[0]));
    const float sl8 = sl2 * 8.0f;
    uint32_t ph = (1u << 2);
    uint32_t sf_ph = 0u;
    uint32_t br_ph = 0u;

#pragma unroll 1
    for (int ti = 0;; ++ti) {
      const int tb = ti & 1;
      mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_trdy[tb])), (ph >> tb) & 1u);
      ph ^= (1u << tb);
      const int t = sm.sTileId[tb];
      if (st == 0) {
        asm volatile("barrier.cta.sync 1, 128;" ::: "memory");
      } else {
        asm volatile("barrier.cta.sync 2, 128;" ::: "memory");
      }
      if (row == 0) mbar_arrive(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_tfree[tb])));
      if (t < 0) break;
      const int h = t / NQ;
      const int qm = t - h * NQ;
      const int g_diag = min((2 * qm) >> 8, NB_A256 - 1);
      float basis = 0.0f;

      constexpr float inv_sl2 = 0x1.f5e464p+8f;
      const float2 moments = reinterpret_cast<const float2*>(Q8_MU)[t];
      const float limit = fmaf(z_tau, moments.y, moments.x);
      if (lane < 16) {
        const int valid = min(128, T_q - 128 * qm);
        sm.sLimit[warp][lane] =
            static_cast<float>(min(max(valid - 8 * lane, 0), 8)) * __frcp_rn(static_cast<float>(valid));
      }
      __syncwarp();
      int n_ex_buf = 0;
      int eb = 0;
      int next_batch = 0;
      int tail_slot = 256;
      float nk_apx = 0.0f;
      float cb_apx = 0.0f;
#pragma unroll 1
      for (int cg = 0; cg <= NB_A256; ++cg) {
        const bool is_end = (cg == NB_A256);
        int n_ex_g = 0;
        int n_fl = 0;
        uint32_t rb = 0u;
        bool do_fl = false;
        if (!is_end) {
          if (cg == next_batch) {
            next_batch += 5;
            const int count = min(5, NB_A256 - cg);
            mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_rt)), (ph >> 5) & 1u);
            ph ^= 1u << 5;
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll 1
            for (int j = 0; j < count; ++j) {
              float values[16];
              tmem_ld16(tbase + row_tmem + j * 32 + st * 16, values);
              const int blk =
                  ((cg + j) == 0 ? g_diag : (cg + j) - static_cast<int>((cg + j) <= g_diag)) * 256 + st * 128 + row;
              bool hit = (2 * qm < sink_blks64) || (blk < sink_blks64) || (blk >= 2 * qm - 1 && blk <= 2 * qm + 2);
              asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
              float partial[4] = {};
#pragma unroll
              for (int a = 0; a < 16; ++a) {
                partial[a & 3] = fmaf(values[a], sm.sLimit[warp][a], partial[a & 3]);
              }
              const float score = (partial[0] + partial[1]) + (partial[2] + partial[3]);
              hit |= score > limit;
              const uint32_t bits = __ballot_sync(0xffffffffu, hit && blk < NB64);
              if (lane == 0) sm.sBits[j][st][lw] = bits;
            }
            asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
            mbar_arrive(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_rt_done)));
          }
          const uint32_t rr4 = (ph >> 16) & 15u;
          const uint32_t rri = rr4 & 7u;
          rb = rri;
          mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_route_rdy[rri])), rr4 >> 3);
          const uint32_t rm = sm.sRouteMeta[rri];
          ph = (ph & ~(15u << 16)) | (((rr4 + 1u) & 15u) << 16);
          n_ex_g = static_cast<int>(rm & 0x1FFu);
          if (__builtin_expect((rm & 0x200u) != 0u, 0)) {
            do_fl = true;
            n_fl = static_cast<int>((rm >> 10) & 0x1FFu);
          }
        } else if (n_ex_buf > 0) {
          do_fl = true;
          n_fl = n_ex_buf;
        }
        if (do_fl) {
          uint32_t pe_l = (ph >> 2) & 1u;
          uint32_t apx_l = (ph >> 4) & 1u;
          wg_run_exact_v3<SmemT>(
              sm, tbase, st, row, lw, tail_slot, n_fl, tail_len64, sl2, basis, sf_ph, pe_l, br_ph, apx_l);
          ph = (ph & ~((1u << 2) | (1u << 4))) | (pe_l << 2) | (apx_l << 4);
          mbar_arrive(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_b_wg[eb])));
          eb ^= 1;
          n_ex_buf = 0;
          tail_slot = 256;
          nk_apx = fmaf(basis - 6.f, -8.f, 52.320300f);
          cb_apx = fmaf(basis - 6.f, -1.500f / 512.0f, 16.76005625f / 512.0f);
        }
        if (is_end) break;

        const int g = (cg == 0 ? g_diag : cg - static_cast<int>(cg <= g_diag));
        if (__builtin_expect(tail_len64 < 64 && g == NB_A256 - 1 && n_ex_g > 0, 0)) {
          const int last = n_ex_buf + n_ex_g - 1;
          if (sm.sExBlk[eb][last] == static_cast<uint32_t>(NB64 - 1)) tail_slot = last;
        }
        const int h_cnt = sm.sExHalfCnt[rb][st];
        const int h_off = n_ex_buf + (st == 0 ? 0 : sm.sExHalfCnt[rb][0]);
        const uint32_t my_knib = (lane < 16) ? sm.sKeepNib[rb][st][lane] : 0u;

        mbar_wait(mb_sf, sf_ph);
        sf_ph ^= 1u;
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        const bool has_tail = (tail_len64 < 64 && (g * 2 + st) == ((NB64 - 1) >> 7));
        float tail_raw = 0.0f;
        if (__builtin_expect(has_tail, 0)) {
          const uint32_t tc = static_cast<uint32_t>(NB64 - 1) & 127u;
          tail_raw = tmem_ld1(s_col + row_tmem + tc);
          asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
          tmem_st1_f(
              s_col + row_tmem + tc, tail_raw + (log2f(static_cast<float>(max(1, tail_len64))) - 6.0f) * inv_sl2);
          asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        }
        float sL[64];
        float sR[64];
        float m0;
        float m1;
        float m2;
        float m3;
        tmem_ld32_raw(s_col + row_tmem + 0u, &sL[0]);
        tmem_ld32_raw(s_col + row_tmem + 32u, &sL[32]);
        tmem_ld32_raw(s_col + row_tmem + 64u, &sR[0]);
        tmem_ld32_raw(s_col + row_tmem + 96u, &sR[32]);
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        m0 = reduce_max32(&sL[0]);
        m1 = reduce_max32(&sL[32]);
        m2 = reduce_max32(&sR[0]);
        m3 = reduce_max32(&sR[32]);

        if (__builtin_expect(cg == 0, 0)) {
          float rm = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3)) * sl2;
          if (!isfinite(rm)) rm = 0.0f;
          const uint32_t pb = br_ph;
          sm.sPairMax[pb][st][row] = rm;
          mbar_arrive(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_br)));
          mbar_wait(static_cast<uint32_t>(__cvta_generic_to_shared(&sm.mb_br)), br_ph);
          br_ph ^= 1u;
          basis = fmaxf(sm.sPairMax[pb][0][row], sm.sPairMax[pb][1][row]);
          const float rme = basis - 6.0f;
          nk_apx = fmaf(rme, -8.0f, 52.320300f);
          cb_apx = fmaf(rme, -1.500f / 512.0f, 16.76005625f / 512.0f);
        }
        int k = 0;
#pragma unroll 1
        for (; k + 7 < h_cnt; k += 8) {
          const float v0 = tmem_ld1(s_col + row_tmem + static_cast<uint32_t>(sm.sExCol[rb][st][k + 0]));
          const float v1 = tmem_ld1(s_col + row_tmem + static_cast<uint32_t>(sm.sExCol[rb][st][k + 1]));
          const float v2 = tmem_ld1(s_col + row_tmem + static_cast<uint32_t>(sm.sExCol[rb][st][k + 2]));
          const float v3 = tmem_ld1(s_col + row_tmem + static_cast<uint32_t>(sm.sExCol[rb][st][k + 3]));
          const float v4 = tmem_ld1(s_col + row_tmem + static_cast<uint32_t>(sm.sExCol[rb][st][k + 4]));
          const float v5 = tmem_ld1(s_col + row_tmem + static_cast<uint32_t>(sm.sExCol[rb][st][k + 5]));
          const float v6 = tmem_ld1(s_col + row_tmem + static_cast<uint32_t>(sm.sExCol[rb][st][k + 6]));
          const float v7 = tmem_ld1(s_col + row_tmem + static_cast<uint32_t>(sm.sExCol[rb][st][k + 7]));
          asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
          sm.sApxEx[h_off + k + 0][row] = __float2bfloat16_rn(v0 * sl2);
          sm.sApxEx[h_off + k + 1][row] = __float2bfloat16_rn(v1 * sl2);
          sm.sApxEx[h_off + k + 2][row] = __float2bfloat16_rn(v2 * sl2);
          sm.sApxEx[h_off + k + 3][row] = __float2bfloat16_rn(v3 * sl2);
          sm.sApxEx[h_off + k + 4][row] = __float2bfloat16_rn(v4 * sl2);
          sm.sApxEx[h_off + k + 5][row] = __float2bfloat16_rn(v5 * sl2);
          sm.sApxEx[h_off + k + 6][row] = __float2bfloat16_rn(v6 * sl2);
          sm.sApxEx[h_off + k + 7][row] = __float2bfloat16_rn(v7 * sl2);
        }
#pragma unroll 1
        for (; k + 3 < h_cnt; k += 4) {
          const float v0 = tmem_ld1(s_col + row_tmem + static_cast<uint32_t>(sm.sExCol[rb][st][k + 0]));
          const float v1 = tmem_ld1(s_col + row_tmem + static_cast<uint32_t>(sm.sExCol[rb][st][k + 1]));
          const float v2 = tmem_ld1(s_col + row_tmem + static_cast<uint32_t>(sm.sExCol[rb][st][k + 2]));
          const float v3 = tmem_ld1(s_col + row_tmem + static_cast<uint32_t>(sm.sExCol[rb][st][k + 3]));
          asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
          sm.sApxEx[h_off + k + 0][row] = __float2bfloat16_rn(v0 * sl2);
          sm.sApxEx[h_off + k + 1][row] = __float2bfloat16_rn(v1 * sl2);
          sm.sApxEx[h_off + k + 2][row] = __float2bfloat16_rn(v2 * sl2);
          sm.sApxEx[h_off + k + 3][row] = __float2bfloat16_rn(v3 * sl2);
        }
#pragma unroll 1
        for (; k < h_cnt; ++k) {
          const float sv = tmem_ld1(s_col + row_tmem + static_cast<uint32_t>(sm.sExCol[rb][st][k]));
          asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
          sm.sApxEx[h_off + k][row] = __float2bfloat16_rn(sv * sl2);
        }
        if (__builtin_expect(has_tail && tail_slot < 256, 0)) {
          sm.sApxEx[tail_slot][row] = __float2bfloat16_rn(tail_raw * sl2);
        }
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        mbar_arrive(mb_se);

        const uint32_t sc8 = __float_as_uint(sl2 * (1.500f / 512.0f));
        const uint64_t code_scale = static_cast<uint64_t>(sc8) * 0x100000001ull;
        uint32_t sb128;
        uint32_t cp128;
        uint32_t pw[16];
        chunk_e4b_scale_u8(fmaxf(fmaxf(m0, m1), fmaxf(m2, m3)), sl8, nk_apx, cb_apx, sb128, cp128);
        const uint64_t bv = (static_cast<uint64_t>(cp128) << 32) | cp128;
        const uint32_t sb4 = sb128 * 0x01010101u;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          pw[w] = e4b_word8_u8(
                      sL[8 * w],
                      sL[8 * w + 1],
                      sL[8 * w + 2],
                      sL[8 * w + 3],
                      sL[8 * w + 4],
                      sL[8 * w + 5],
                      sL[8 * w + 6],
                      sL[8 * w + 7],
                      code_scale,
                      bv) &
                  __shfl_sync(0xffffffffu, my_knib, w);
          pw[4 + w] = e4b_word8_u8(
                          sL[32 + 8 * w],
                          sL[32 + 8 * w + 1],
                          sL[32 + 8 * w + 2],
                          sL[32 + 8 * w + 3],
                          sL[32 + 8 * w + 4],
                          sL[32 + 8 * w + 5],
                          sL[32 + 8 * w + 6],
                          sL[32 + 8 * w + 7],
                          code_scale,
                          bv) &
                      __shfl_sync(0xffffffffu, my_knib, 4 + w);
          pw[8 + w] = e4b_word8_u8(
                          sR[8 * w],
                          sR[8 * w + 1],
                          sR[8 * w + 2],
                          sR[8 * w + 3],
                          sR[8 * w + 4],
                          sR[8 * w + 5],
                          sR[8 * w + 6],
                          sR[8 * w + 7],
                          code_scale,
                          bv) &
                      __shfl_sync(0xffffffffu, my_knib, 8 + w);
          pw[12 + w] = e4b_word8_u8(
                           sR[32 + 8 * w],
                           sR[32 + 8 * w + 1],
                           sR[32 + 8 * w + 2],
                           sR[32 + 8 * w + 3],
                           sR[32 + 8 * w + 4],
                           sR[32 + 8 * w + 5],
                           sR[32 + 8 * w + 6],
                           sR[32 + 8 * w + 7],
                           code_scale,
                           bv) &
                       __shfl_sync(0xffffffffu, my_knib, 12 + w);
        }
        mbar_wait(mb_pe, (ph >> 2) & 1u);
        ph ^= (1u << 2);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        tmem_st1(sfa_col + row_tmem, sb4);
        tmem_st1(sfa_col + 4u + row_tmem, sb4);
        tmem_st16(p_col + row_tmem, pw);
        asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        mbar_arrive(mb_pf);
        n_ex_buf += n_ex_g;
      }
      if constexpr (kDumpState) {
        const int qrow = 128 * qm + row;
        if (st == 0 && qrow < T_q) STATE_BASIS[static_cast<size_t>(h) * T_q + qrow] = basis;
      }
    }
  }
  __syncthreads();
  if (warp == 12) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" ::"r"(tbase) : "memory");
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    const int done = atomicAdd(&CTR[1], 1) + 1;
    if (done == static_cast<int>(gridDim.x)) {
      CTR[0] = 0;
      CTR[1] = 0;
    }
  }
}

}  // namespace sglang::sol_attn2_sm100::detail
