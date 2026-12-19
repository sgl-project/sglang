// DeepSeek-V4.1 native MXFP4 KV sparse attention, HIP kernels for gfx950.
//
// Row layout (368 bytes): 224 B packed E2M1 NoPE (448 values, low nibble
// first), 14 B UE8M0 block-32 scales, 2 B pad, 128 B BF16 RoPE (64 values).
// Q is BF16 [n, h, 512] (448 NoPE + 64 RoPE). One 256-thread program serves one
// (query row, 16-head tile); 64 keys per step, staged by LDS DMA (double buffer).
//   QK NoPE: v_mfma_scale_f32_16x16x128_f8f6f4, A = Q as two residual e4m3
//            terms with block-32 scales, B = raw E2M1 payload + cache UE8 scale.
//   QK RoPE: v_mfma_f32_16x16x32_bf16 (exact BF16).
//   PV NoPE: ds_read_b64_tr_b4 + v_cvt_scalef32_pk_bf16_fp4 (exact per-key
//            UE8) + BF16 MFMA; PV RoPE: BF16 MFMA on the staged RoPE rows.
// No cache-wide dequant workspace. Prefill and decode are separate kernels.
#pragma once

#ifndef USE_ROCM
#error "mxfp4_attention.cuh targets gfx950; it uses MX MFMA and ds_read_b64_tr_b4"
#endif

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <hip/hip_runtime.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {
namespace dsv41_mxfp4_attention {
typedef int v8i __attribute__((ext_vector_type(8)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef __bf16 v8bf __attribute__((ext_vector_type(8)));
typedef __bf16 v2bf __attribute__((ext_vector_type(2)));
typedef int v2i __attribute__((ext_vector_type(2)));
typedef uint32_t v4u __attribute__((ext_vector_type(4)));
union U8BF {
  v8bf v;
  uint32_t u[4];
  uint4 q;
};
#define AS3(p) ((__attribute__((address_space(3))) void*)(void*)(p))

__device__ __forceinline__ float xmax32(float x) {
  auto r = __builtin_amdgcn_permlane32_swap(__float_as_uint(x), __float_as_uint(x), false, false);
  return fmaxf(__uint_as_float(r[0]), __uint_as_float(r[1]));
}
__device__ __forceinline__ float xmax16(float x) {
  auto r = __builtin_amdgcn_permlane16_swap(__float_as_uint(x), __float_as_uint(x), false, false);
  return fmaxf(__uint_as_float(r[0]), __uint_as_float(r[1]));
}
__device__ __forceinline__ float xsum32(float x) {
  auto r = __builtin_amdgcn_permlane32_swap(__float_as_uint(x), __float_as_uint(x), false, false);
  return __uint_as_float(r[0]) + __uint_as_float(r[1]);
}
__device__ __forceinline__ float xsum16(float x) {
  auto r = __builtin_amdgcn_permlane16_swap(__float_as_uint(x), __float_as_uint(x), false, false);
  return __uint_as_float(r[0]) + __uint_as_float(r[1]);
}
__device__ __forceinline__ uint32_t ldsaddr(const void* p) {
  return (uint32_t)(uintptr_t)(const __attribute__((address_space(3))) void*)p;
}
__device__ __forceinline__ v4u ds128(uint32_t a) {
  v4u r;
  asm volatile("ds_read_b128 %0, %1" : "=v"(r) : "v"(a));
  return r;
}
__device__ __forceinline__ v2i dstr4(uint32_t a) {
  v2i r;
  asm volatile("ds_read_b64_tr_b4 %0, %1" : "=v"(r) : "v"(a));
  return r;
}

struct Args {
  const uint16_t* q;
  long qs, qh;
  const uint8_t* raw0;
  long rs0;
  int cap0;
  const char* idx0;
  long is0;
  int width0;
  const char* len0;
  long ls0;
  const uint8_t* raw1;
  long rs1;
  int cap1;
  const char* idx1;
  long is1;
  int width1;
  const char* len1;
  long ls1;
  int has_extra;
  const float* sink;
  const char* active;
  const char* loc;
  int ln;
  const float* freqs;
  long fs;
  int fn;
  const char* pos;
  uint16_t* out;
  long os, oh;
  int n, H;
  float sm2;
  int idx64_0, idx64_1, len64_0, len64_1, act64, loc64, pos64;
  float* part;
  float* stat;
  int nsplit;
  int rot_done;  // split partials already carry the inverse RoPE (combine skips it)
};

__device__ __forceinline__ long ldi(const char* p, long i, int is64) {
  return is64 ? ((const long*)p)[i] : (long)((const int*)p)[i];
}

// element d of partial row i (512 FP32 values per row)
__device__ __forceinline__ void part_st(float* part, long i, int d, float v) {
  part[i * 512 + d] = v;
}
// eight consecutive values d0..d0+7 of partial row i
__device__ __forceinline__ void part_ld8(const float* part, long i, int d0, float4& x0, float4& x1) {
  const float4* pv = (const float4*)(part + i * 512 + d0);
  x0 = pv[0];
  x1 = pv[1];
}

// slot id of key `col` of the block, or -1 when outside the length / cache
__device__ __forceinline__ int slot_of(const char* row, int is64, int col, int len, int cap) {
  if (col >= len) return -1;
  const long s = ldi(row, col, is64);
  return (s >= 0 && s < cap) ? (int)s : -1;
}

// Decode QK runs in BF16 (K NoPE dequantized from E2M1 + UE8, exact in BF16;
// Q stays BF16). Split decode partitions tiles by index-table width and
// applies the inverse RoPE in its own epilogue.

// Wait until at most `pending` KV tile issues (6 loads per thread each) remain.
__device__ __forceinline__ void wait_tiles(int pending) {
  switch (pending) {
    case 0:
      asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
      break;
    case 1:
      asm volatile("s_waitcnt vmcnt(6)" ::: "memory");
      break;
    case 2:
      asm volatile("s_waitcnt vmcnt(12)" ::: "memory");
      break;
    default:
      asm volatile("s_waitcnt vmcnt(18)" ::: "memory");
      break;
  }
}

// Shared body of the prefill and decode kernels. KB = KV tile buffers in LDS:
// prefill uses one (3 waves/SIMD); decode, whose grid is small, uses two so the
// next tile's DMA overlaps the current tile's math.
template <bool SPLIT, int KB, bool DEC = false>
__device__ __forceinline__ void mx_body(const Args& a) {
  // Slot ids of up to WT tiles live in LDS, so the KV DMA of tiles b+1 and b+2
  // never waits behind index loads; tile 0 and 1 are issued before Q is quantized.
  constexpr int WT = (KB == 1) ? 4 : (KB <= 4 ? 8 : 16);
  const int token = blockIdx.x, h0 = blockIdx.y * 16, bz = blockIdx.z;
  const int T = threadIdx.x & 255, w = T >> 6, L = T & 63, g = L >> 4, c = L & 15;
  // The BF16-QK decode keeps Q in registers: no LDS copy of the quantized Q.
  // q8 holds the two e4m3 Q terms, or (BF16-QK decode) Q NoPE as BF16 rows of 456.
  constexpr bool QB = DEC;
  __shared__ __attribute__((aligned(16))) uint8_t q8[QB ? 1 : 2][16][QB ? 16 : 528];
  __shared__ __attribute__((aligned(16))) uint8_t qsc[QB ? 1 : 2][16][16];
  __shared__ __attribute__((aligned(16))) uint16_t qb[QB ? 16 : 1][QB ? 456 : 8];
  __shared__ __attribute__((aligned(16))) uint8_t kv[KB][64][256];
  __shared__ __attribute__((aligned(16))) uint8_t ro[KB][64][128];
  __shared__ __attribute__((aligned(16))) float sct[16][64];
  __shared__ __attribute__((aligned(16))) float sS[16][68];
  __shared__ int kok[64];
  __shared__ int sl[WT * 64];

  // Front-loaded loads (no dependent chain): Q, the first window's slot ids
  // (SWA-only rows: one 128-entry row, independent of the length) and the
  // row metadata are all issued before any of them is consumed; liveness and
  // lengths mask them afterwards.
  const int qhh = T >> 4, qfb = T & 15, qhead = h0 + qhh;
  const bool qin = qfb < 14 && qhead < a.H;
  constexpr bool BQK = DEC;
  v4u qv[4];
  U8BF qra[2];
  auto load_q = [&]() {
#pragma unroll
    for (int j = 0; j < 4; ++j)
      qv[j] =
          qin ? *(const v4u*)(a.q + (long)token * a.qs + (long)qhead * a.qh + qfb * 32 + 8 * j) : (v4u){0u, 0u, 0u, 0u};
#pragma unroll
    for (int m = 0; m < 2; ++m)
      qra[m].q = (h0 + c < a.H)
                     ? *(const uint4*)(a.q + (long)token * a.qs + (long)(h0 + c) * a.qh + 448 + 32 * m + 8 * g)
                     : make_uint4(0u, 0u, 0u, 0u);
  };
  // Decode issues Q before the row metadata; prefill (long rows, large grid)
  // keeps it after, which measured faster there.
  if (DEC) load_q();
  // SWA-only rows (target decode: 128-entry window; DSPARK draft verify:
  // 192-entry window) fit in one 256-thread pass, so every slot id of the
  // first window is loaded up front.
  // Split SWA-only decode partitions the tiles by the index-table width
  // (known before any load) instead of the row length, so a split program can
  // also load its slot ids up front; tiles past the row length are masked.
  const bool wpart = DEC && SPLIT;
  const int nbw0 = (a.width0 + 63) >> 6;
  const int nbw = nbw0 + (a.has_extra ? ((a.width1 + 63) >> 6) : 0);
  const int w0 = wpart ? (int)(((long)nbw * bz) / a.nsplit) : 0;
  const int w1 = wpart ? (int)(((long)nbw * (bz + 1)) / a.nsplit) : 0;
  const char* irow0 = a.idx0 + (long)token * a.is0 * (a.idx64_0 ? 8 : 4);
  const char* irow1 = a.idx1 + (long)token * a.is1 * (a.idx64_1 ? 8 : 4);
  const int eb = w0 + (T >> 6);
  const bool eprim = !wpart || eb < nbw0;
  const int ecol = wpart ? (((eprim ? eb : eb - nbw0) << 6) + (T & 63)) : T;
  // Metadata tensors may be shorter than the query batch (including empty).
  // Do not issue any row-dependent metadata load until its row is in bounds.
  const bool meta_row = token < a.ln;
  const bool early_slots = DEC && (wpart || (!SPLIT && !a.has_extra)) && T < 256 &&
                           ecol < (eprim ? a.width0 : a.width1) && T < (wpart ? min(w1 - w0, WT) : WT) * 64 && meta_row;
  const long pre_slot = early_slots ? (eprim ? ldi(irow0, ecol, a.idx64_0) : ldi(irow1, ecol, a.idx64_1)) : -1;
  const long act_v = a.active ? ldi(a.active, 0, a.act64) : (long)a.n;
  const long loc_v = (a.loc && meta_row) ? ldi(a.loc, token, a.loc64) : 1;
  const long l0_v = meta_row ? ldi(a.len0, (long)token * a.ls0, a.len64_0) : 0;
  const long l1_v = (meta_row && a.has_extra) ? ldi(a.len1, (long)token * a.ls1, a.len64_1) : 0;
  // Split decode applies the inverse RoPE in its epilogue: the position is
  // loaded with the row metadata and the cos/sin row right after, so neither
  // is on the critical path (the combine kernel then skips both loads).
  constexpr bool EROT = DEC && SPLIT;
  const long rpos_v = (EROT && a.freqs && meta_row) ? ldi(a.pos, token, a.pos64) : -1;
  const int live_count = (int)(act_v < 0 ? 0 : (act_v > a.n ? a.n : act_v));
  bool live = token < live_count && meta_row;
  if (a.loc) live = live && loc_v > 0;
  int len0 = 0, len1 = 0;
  if (live) {
    len0 = (int)(l0_v < 0 ? 0 : (l0_v > a.width0 ? a.width0 : l0_v));
    if (a.has_extra) len1 = (int)(l1_v < 0 ? 0 : (l1_v > a.width1 ? a.width1 : l1_v));
  }
  const int nb0 = (len0 + 63) >> 6, NB = nb0 + ((len1 + 63) >> 6);
  float4 rcs = make_float4(1.f, 0.f, 1.f, 0.f);
  if constexpr (EROT) {
    if (a.freqs && w == 3 && rpos_v >= 0 && rpos_v < a.fn) rcs = *(const float4*)(a.freqs + rpos_v * a.fs + 4 * c);
  }
  // tiles below pb index the primary stream
  const int pb = wpart ? nbw0 : nb0;
  // Decode splits the tile range of a row across blockIdx.z.
  const int t0 = wpart ? w0 : SPLIT ? (int)(((long)NB * bz) / a.nsplit) : 0;
  const int t1 = wpart ? (a.has_extra ? w1 : min(w1, NB)) : SPLIT ? (int)(((long)NB * (bz + 1)) / a.nsplit) : NB;

  auto issue = [&](int buf, int b, int tb) {
    const int seg = b < pb ? 1 : 0;  // 1 = primary
    const uint8_t* raw = seg ? a.raw0 : a.raw1;
    const long rs = seg ? a.rs0 : a.rs1;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int key = (4 * w + i) * 4 + (L >> 4);
      const int s = sl[tb * 64 + key];
      const int lc = (L & 15) ^ (key & 15);
      __builtin_amdgcn_global_load_lds(
          (void*)(raw + (long)(s >= 0 ? s : 0) * rs + lc * 16), AS3(&kv[buf][(4 * w + i) * 4][0]), 16, 0, 0);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int key = (2 * w + i) * 8 + (L >> 3);
      const int s = sl[tb * 64 + key];
      const int lc = (L & 7) ^ (key & 7);
      __builtin_amdgcn_global_load_lds(
          (void*)(raw + (long)(s >= 0 ? s : 0) * rs + 240 + lc * 16), AS3(&ro[buf][(2 * w + i) * 8][0]), 16, 0, 0);
    }
  };

  auto stage = [&](int wb, int nt) {
    for (int j = T; j < nt * 64; j += 256) {
      const int b = wb + (j >> 6);
      const bool prim = b < pb;
      const int col = ((prim ? b : b - pb) << 6) + (j & 63);
      if (early_slots && j == T && wb == t0) {
        sl[j] =
            (col < (prim ? len0 : len1) && pre_slot >= 0 && pre_slot < (prim ? a.cap0 : a.cap1)) ? (int)pre_slot : -1;
        continue;
      }
      sl[j] = prim ? slot_of(irow0, a.idx64_0, col, len0, a.cap0) : slot_of(irow1, a.idx64_1, col, len1, a.cap1);
    }
  };
  // Q is loaded before the first KV DMA: memory loads complete in issue order,
  // so a Q load issued after the DMA would make quantization wait for the tile.
  if constexpr (DEC) {
    if (!live) {
#pragma unroll
      for (int j = 0; j < 4; ++j)
        qv[j] = (v4u){0u, 0u, 0u, 0u};
#pragma unroll
      for (int m = 0; m < 2; ++m)
        qra[m].q = make_uint4(0u, 0u, 0u, 0u);
    }
  } else {
    // Prefill: original guarded Q loads after the metadata.
    const bool qok = live && qin;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      qv[j] =
          qok ? *(const v4u*)(a.q + (long)token * a.qs + (long)qhead * a.qh + qfb * 32 + 8 * j) : (v4u){0u, 0u, 0u, 0u};
    const int head = h0 + c;
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      if (live && head < a.H)
        qra[m].q = *(const uint4*)(a.q + (long)token * a.qs + (long)head * a.qh + 448 + 32 * m + 8 * g);
      else
        qra[m].q = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  // The first window's slot table and KV DMA go out before Q is quantized.
  if (t0 < t1) {
    const int nt = min(t1 - t0, WT);
    stage(t0, nt);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < KB; ++i)
      if (i < nt) issue(i, t0 + i, i);
  }
  if constexpr (BQK) {  // Q NoPE as BF16 rows in LDS (read by the QK MFMA A operand)
    if (qfb < 14) {
#pragma unroll
      for (int j = 0; j < 4; ++j)
        *(v4u*)&qb[qhh][qfb * 32 + 8 * j] = qv[j];
    }
  }
  if constexpr (!BQK) {  // Q NoPE -> two e4m3 residual terms in LDS (done before any loop state is live)
    float x[32];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const v4u v = qv[j];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        x[8 * j + 2 * k] = __uint_as_float(v[k] << 16);
        x[8 * j + 2 * k + 1] = __uint_as_float(v[k] & 0xFFFF0000u);
      }
    }
#pragma unroll
    for (int term = 0; term < 2; ++term) {
      float amax = 0.f;
#pragma unroll
      for (int j = 0; j < 32; ++j)
        amax = fmaxf(amax, fabsf(x[j]));
      const int e = (__float_as_uint(amax) >> 23) & 255;
      const int code = max(e - 7, 1);
      const float inv = __uint_as_float((uint32_t)(254 - code) << 23);
      const float scl = __uint_as_float((uint32_t)code << 23);
#pragma unroll
      for (int j = 0; j < 32; j += 4) {
        int pk = __builtin_amdgcn_cvt_pk_fp8_f32(x[j] * inv, x[j + 1] * inv, 0, false);
        pk = __builtin_amdgcn_cvt_pk_fp8_f32(x[j + 2] * inv, x[j + 3] * inv, pk, true);
        *(int*)&q8[term][qhh][qfb * 32 + j] = pk;
        x[j] -= __builtin_amdgcn_cvt_f32_fp8(pk, 0) * scl;
        x[j + 1] -= __builtin_amdgcn_cvt_f32_fp8(pk, 1) * scl;
        x[j + 2] -= __builtin_amdgcn_cvt_f32_fp8(pk, 2) * scl;
        x[j + 3] -= __builtin_amdgcn_cvt_f32_fp8(pk, 3) * scl;
      }
      qsc[term][qhh][qfb] = (uint8_t)code;
    }
  }

  float mh = -INFINITY, lh = 0.f;
  v4f acc[8];
#pragma unroll
  for (int f = 0; f < 8; ++f)
    acc[f] = (v4f){0.f, 0.f, 0.f, 0.f};
  const int k2 = c >> 1, which = c & 1;

#pragma unroll 1
  for (int wb = t0; wb < t1; wb += WT) {
    const int nt = min(t1 - wb, WT);
    if (wb != t0) {
      __syncthreads();
      stage(wb, nt);
      __syncthreads();
#pragma unroll
      for (int i = 0; i < KB; ++i)
        if (i < nt) issue(i, wb + i, i);
    }
#pragma unroll 1
    for (int tb = 0; tb < nt; ++tb) {
      const int buf = (KB == 1) ? 0 : (tb % KB);
      wait_tiles(min(KB, nt - tb) - 1);
      __syncthreads();
      {  // scales of this tile from the staged row bytes 224..237
        const int key = T >> 2, part = T & 3;
        const bool ok = sl[tb * 64 + key] >= 0;
        const uint32_t sw = *(const uint32_t*)&kv[buf][key][(14 ^ (key & 15)) * 16 + part * 4];
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
          const int blk = part * 4 + bi;
          const uint32_t e_ = (sw >> (8 * bi)) & 255u;
          sct[blk][key] = (ok && blk < 14) ? __uint_as_float(e_ == 0u ? 0x00400000u : (e_ << 23)) : 1.0f;
        }
        if (part == 0) kok[key] = ok;
        if (!ok) {
          uint4* z = (uint4*)&ro[buf][key][part * 32];
          z[0] = make_uint4(0u, 0u, 0u, 0u);
          z[1] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");  // QK reads only this wave's keys
      {                                                   // QK for keys 16w + c
        const int n = 16 * w + c;
        v4f s = {0.f, 0.f, 0.f, 0.f};
        if constexpr (BQK) {
          // 14 steps of 32 dims: K = 8 E2M1 values (4 payload bytes) of key n
          // at dims 32 st + 8 g, scaled by its block-32 UE8 into exact BF16.
          uint32_t kw4[14];
#pragma unroll
          for (int st = 0; st < 14; ++st)
            kw4[st] = *(const uint32_t*)&kv[buf][n][((st ^ (n & 15)) * 16) + 4 * g];
          // Two independent accumulators (even / odd steps) halve the MFMA
          // dependency chain; they are summed before the RoPE part.
          v4f s1 = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int st = 0; st < 14; ++st) {
            const float sc = sct[st][n];
            U8BF kb;
            kb.u[0] = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_scalef32_pk_bf16_fp4(kw4[st], sc, 0));
            kb.u[1] = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_scalef32_pk_bf16_fp4(kw4[st], sc, 1));
            kb.u[2] = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_scalef32_pk_bf16_fp4(kw4[st], sc, 2));
            kb.u[3] = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_scalef32_pk_bf16_fp4(kw4[st], sc, 3));
            U8BF qa;
            qa.q = *(const uint4*)&qb[c][32 * st + 8 * g];
            if (st & 1)
              s1 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(qa.v, kb.v, s1, 0, 0, 0);
            else
              s = __builtin_amdgcn_mfma_f32_16x16x32_bf16(qa.v, kb.v, s, 0, 0, 0);
          }
          s += s1;
        } else {
#pragma unroll
          for (int t = 0; t < 4; ++t) {
            v4u kw = ds128(ldsaddr(&kv[buf][n][((4 * t + g) ^ (n & 15)) * 16]));
            asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(kw)::"memory");
            const v8i bq = {(int)kw.x, (int)kw.y, (int)kw.z, (int)kw.w, 0, 0, 0, 0};
            const int sb = (int)(__float_as_uint(sct[t * 4 + g][n]) >> 23);
#pragma unroll
            for (int term = 0; term < 2; ++term) {
              const v4u a0 = *(const v4u*)&q8[term][c][t * 128 + 16 * g];
              const v4u a1 = *(const v4u*)&q8[term][c][t * 128 + 64 + 16 * g];
              const v8i qa_ =
                  (v8i){(int)a0.x, (int)a0.y, (int)a0.z, (int)a0.w, (int)a1.x, (int)a1.y, (int)a1.z, (int)a1.w};
              s = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(
                  qa_, bq, s, 0, 4, 0, (int)qsc[term][c][t * 4 + g], 0, sb);
            }
          }
        }
#pragma unroll
        for (int m = 0; m < 2; ++m) {
          v4u rr = ds128(ldsaddr(&ro[buf][n][((4 * m + g) ^ (n & 7)) * 16]));
          asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(rr)::"memory");
          U8BF rb;
          rb.q = make_uint4(rr.x, rr.y, rr.z, rr.w);
          s = __builtin_amdgcn_mfma_f32_16x16x32_bf16(qra[m].v, rb.v, s, 0, 0, 0);
        }
        const bool okk = kok[n];
#pragma unroll
        for (int r = 0; r < 4; ++r)
          sS[4 * g + r][n] = okk ? s[r] * a.sm2 : -INFINITY;
      }
      asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
      float p[2][8];
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const float4 x0 = *(const float4*)&sS[c][32 * kk + 8 * g];
        const float4 x1 = *(const float4*)&sS[c][32 * kk + 8 * g + 4];
        p[kk][0] = x0.x;
        p[kk][1] = x0.y;
        p[kk][2] = x0.z;
        p[kk][3] = x0.w;
        p[kk][4] = x1.x;
        p[kk][5] = x1.y;
        p[kk][6] = x1.z;
        p[kk][7] = x1.w;
      }
      float mx = -INFINITY;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk)
#pragma unroll
        for (int j = 0; j < 8; ++j)
          mx = fmaxf(mx, p[kk][j]);
      mx = xmax32(xmax16(mx));
      const bool grow = mx > mh + 8.f;
      const float mn = grow ? mx : mh;
      const float safe = (mn == -INFINITY) ? 0.f : mn;
      const float al = grow ? ((mh == -INFINITY) ? 0.f : exp2f(mh - safe)) : 1.f;
      float sm = 0.f;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          p[kk][j] = __builtin_amdgcn_exp2f(p[kk][j] - safe);
          sm += p[kk][j];
        }
      sm = xsum32(xsum16(sm));
      lh = lh * al + sm;
      mh = mn;
      if (__builtin_amdgcn_ballot_w64(grow)) {
        float alr[4];
#pragma unroll
        for (int r = 0; r < 4; ++r)
          alr[r] = __shfl(al, 4 * g + r);
#pragma unroll
        for (int f = 0; f < 8; ++f)
#pragma unroll
          for (int r = 0; r < 4; ++r)
            acc[f][r] *= alr[r];
      }
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        U8BF pa;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const v2bf hv = {(__bf16)p[kk][2 * j], (__bf16)p[kk][2 * j + 1]};
          pa.u[j] = __builtin_bit_cast(uint32_t, hv);
        }
        const int key = 32 * kk + 8 * g + k2;
        if (w < 3) {
          v2i tra[4];
#pragma unroll
          for (int q = 0; q < 4; ++q)
            tra[q] = dstr4(ldsaddr(&kv[buf][key][((4 * w + q) ^ (key & 15)) * 16 + which * 8]));
          asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(tra[0]), "+v"(tra[1]), "+v"(tra[2]), "+v"(tra[3])::"memory");
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const int fp = 4 * w + q;
            const v2i tq = tra[q];
            const float* sfa = &sct[fp][32 * kk + 8 * g];
            U8BF b0, b1;
#pragma unroll
            for (int k = 0; k < 8; k += 2) {
              const uint32_t word = (k < 4) ? (uint32_t)tq.x : (uint32_t)tq.y;
              v2bf ra, rb;
              if ((k & 3) == 0) {
                ra = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp4(word, sfa[k], 0);
                rb = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp4(word, sfa[k + 1], 1);
              } else {
                ra = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp4(word, sfa[k], 2);
                rb = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp4(word, sfa[k + 1], 3);
              }
              const uint32_t pa_ = __builtin_bit_cast(uint32_t, ra), pb_ = __builtin_bit_cast(uint32_t, rb);
              // lo halves -> b0, hi halves -> b1: one v_perm_b32 each
              b0.u[k >> 1] = __builtin_amdgcn_perm(pb_, pa_, 0x05040100u);
              b1.u[k >> 1] = __builtin_amdgcn_perm(pb_, pa_, 0x07060302u);
            }
            acc[2 * q] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(pa.v, b0.v, acc[2 * q], 0, 0, 0);
            acc[2 * q + 1] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(pa.v, b1.v, acc[2 * q + 1], 0, 0, 0);
          }
        } else {
          v2i tra[2];
#pragma unroll
          for (int q = 0; q < 2; ++q)
            tra[q] = dstr4(ldsaddr(&kv[buf][key][((12 + q) ^ (key & 15)) * 16 + which * 8]));
          asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(tra[0]), "+v"(tra[1])::"memory");
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            const int fp = 12 + q;
            const v2i tq = tra[q];
            const float* sfa = &sct[fp][32 * kk + 8 * g];
            U8BF b0, b1;
#pragma unroll
            for (int k = 0; k < 8; k += 2) {
              const uint32_t word = (k < 4) ? (uint32_t)tq.x : (uint32_t)tq.y;
              v2bf ra, rb;
              if ((k & 3) == 0) {
                ra = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp4(word, sfa[k], 0);
                rb = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp4(word, sfa[k + 1], 1);
              } else {
                ra = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp4(word, sfa[k], 2);
                rb = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp4(word, sfa[k + 1], 3);
              }
              const uint32_t pa_ = __builtin_bit_cast(uint32_t, ra), pb_ = __builtin_bit_cast(uint32_t, rb);
              // lo halves -> b0, hi halves -> b1: one v_perm_b32 each
              b0.u[k >> 1] = __builtin_amdgcn_perm(pb_, pa_, 0x05040100u);
              b1.u[k >> 1] = __builtin_amdgcn_perm(pb_, pa_, 0x07060302u);
            }
            acc[2 * q] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(pa.v, b0.v, acc[2 * q], 0, 0, 0);
            acc[2 * q + 1] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(pa.v, b1.v, acc[2 * q + 1], 0, 0, 0);
          }
        }
        if (w == 3) {
          // RoPE PV: lane column c owns dims 4c..4c+3 (one per accumulator),
          // so each key is a single 64-bit LDS read. Invalid rows were zeroed.
          uint2 rv[8];
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const int key = 32 * kk + 8 * g + k;
            rv[k] = *(const uint2*)&ro[buf][key][(((c >> 1) ^ (key & 7)) * 16) + 8 * (c & 1)];
          }
          U8BF b[4];
#pragma unroll
          for (int k = 0; k < 8; k += 2) {
            b[0].u[k >> 1] = __builtin_amdgcn_perm(rv[k + 1].x, rv[k].x, 0x05040100u);
            b[1].u[k >> 1] = __builtin_amdgcn_perm(rv[k + 1].x, rv[k].x, 0x07060302u);
            b[2].u[k >> 1] = __builtin_amdgcn_perm(rv[k + 1].y, rv[k].y, 0x05040100u);
            b[3].u[k >> 1] = __builtin_amdgcn_perm(rv[k + 1].y, rv[k].y, 0x07060302u);
          }
#pragma unroll
          for (int j = 0; j < 4; ++j)
            acc[4 + j] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(pa.v, b[j].v, acc[4 + j], 0, 0, 0);
        }
      }
      __syncthreads();
      if (tb + KB < nt) issue(buf, wb + tb + KB, tb + KB);
    }
  }

  if constexpr (SPLIT) {
    // fp32 partial normalised by its own denominator, plus (max, denominator).
    const long base = ((long)token * a.nsplit + bz) * a.H;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int hl = 4 * g + r, head = h0 + hl;
      const float mr = __shfl(mh, hl), l = __shfl(lh, hl);
      if (head >= a.H) continue;
      const float inv = l > 0.f ? 1.f / l : 0.f;
      float v8[8];
#pragma unroll
      for (int f = 0; f < 8; ++f)
        v8[f] = acc[f][r] * inv;
      if (EROT && a.freqs && w == 3) {
        // dims 448 + 4c .. + 3: pairs (448+4c, +1) and (+2, +3)
        const float e0 = v8[4], o0 = v8[5], e1 = v8[6], o1 = v8[7];
        v8[4] = fmaf(e0, rcs.x, o0 * rcs.y);
        v8[5] = fmaf(o0, rcs.x, (-e0) * rcs.y);
        v8[6] = fmaf(e1, rcs.z, o1 * rcs.w);
        v8[7] = fmaf(o1, rcs.z, (-e1) * rcs.w);
      }
#pragma unroll
      for (int f = 0; f < 8; ++f)
        part_st(a.part, base + head, (w == 3 && f >= 4) ? 448 + 4 * c + (f - 4) : 128 * w + 16 * f + c, v8[f]);
      if (w == 0 && c == 0) {
        a.stat[(base + head) * 2] = mr;
        a.stat[(base + head) * 2 + 1] = l;
      }
    }
    return;
  }
  uint16_t* stg = (uint16_t*)&kv[0][0][0];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int hl = 4 * g + r, head = h0 + hl;
    const float mr = __shfl(mh, hl);
    float l = __shfl(lh, hl);
    float factor = 1.f;
    bool keep = live;
    if (a.sink) {
      const float sk = head < a.H ? a.sink[head] * 1.4426950408889634f : -INFINITY;
      const float mf = fmaxf(mr, sk);
      const float sf = (fabsf(mf) == INFINITY) ? 0.f : mf;
      factor = (mr == -INFINITY) ? 0.f : exp2f(mr - sf);
      l = l * factor + exp2f(sk - sf);
      keep = keep && sk != INFINITY;
    }
    const float inv = (keep && l > 0.f) ? factor / l : 0.f;
#pragma unroll
    for (int f = 0; f < 8; ++f)
      stg[hl * 520 + ((w == 3 && f >= 4) ? 448 + 4 * c + (f - 4) : 128 * w + 16 * f + c)] =
          __builtin_bit_cast(uint16_t, (__bf16)(acc[f][r] * inv));
  }
  __syncthreads();
  {
    const int hr = T >> 4, cq = (T & 15) * 32, head = h0 + hr;
    if (head < a.H) {
      v4u v[4];
      const v4u* sv = (const v4u*)(stg + hr * 520 + cq);
#pragma unroll
      for (int k = 0; k < 4; ++k)
        v[k] = sv[k];
      if (a.freqs) {
        const long pos = live ? ldi(a.pos, token, a.pos64) : -1;
        if (pos < 0 || pos >= a.fn) {
#pragma unroll
          for (int k = 0; k < 4; ++k)
            v[k] = (v4u){0u, 0u, 0u, 0u};
        } else if (cq >= 448) {
          const float* fr = a.freqs + pos * a.fs + (cq - 448);
#pragma unroll
          for (int k = 0; k < 4; ++k)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const uint32_t u = v[k][j];
              const float e = __uint_as_float(u << 16), o = __uint_as_float(u & 0xFFFF0000u);
              const int d = 8 * k + 2 * j;
              const float cs = fr[d], sn = fr[d + 1];
              const float re = fmaf(e, cs, o * sn), rod = fmaf(o, cs, (-e) * sn);
              const v2bf rr = {(__bf16)re, (__bf16)rod};
              v[k][j] = __builtin_bit_cast(uint32_t, rr);
            }
        }
      }
      v4u* dv = (v4u*)(a.out + (long)token * a.os + (long)head * a.oh + cq);
#pragma unroll
      for (int k = 0; k < 4; ++k)
        dv[k] = v[k];
    }
  }
}
// Prefill: one KV tile buffer, 3 waves/SIMD. SPLIT is used for short chunks
// (few query rows over a long sparse window), where the row x head-tile grid
// alone cannot fill the GPU; the window is then split like decode.
template <bool SPLIT>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(3, 3))) void dsv41_mx_prefill(const Args a) {
  mx_body<SPLIT, 1>(a);
}
template <bool SPLIT, int KB>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(2, 2))) void dsv41_mx_decode(const Args a) {
  mx_body<SPLIT, KB, true>(a);
}
// Decode combine: one 64-thread program per (row, head), 8 dims per thread.
// All split statistics and partial rows are loaded up front (up to 16
// splits per pass) so the reads overlap instead of forming a latency chain.
template <int DCU>
__global__ __launch_bounds__(64 * 1) void dsv41_mx_combine(const Args a) {
  const int token = blockIdx.x, head = blockIdx.y * 1 + (int)(threadIdx.x >> 6), T = threadIdx.x & 63, d0 = 8 * T;
  if (head >= a.H) return;
  // Every independent load (liveness, position, sink, stats, partials) is
  // issued before any is used, so the program pays one memory round trip.
  const long act_v = a.active ? ldi(a.active, 0, a.act64) : (long)a.n;
  const long loc_v = a.loc ? ldi(a.loc, min(token, max(a.ln - 1, 0)), a.loc64) : 1;
  const long pos_v = a.freqs ? ldi(a.pos, token, a.pos64) : 0;
  const float sk_raw = a.sink ? a.sink[head] : 0.f;
  const long base = (long)token * a.nsplit * a.H + head;
  float sm[DCU], sl_[DCU];
  float M = -INFINITY;
#pragma unroll
  for (int s = 0; s < DCU; ++s) {
    const bool on = s < a.nsplit;
    const float2 st = on ? *(const float2*)&a.stat[(base + (long)s * a.H) * 2] : make_float2(-INFINITY, 0.f);
    sm[s] = st.x;
    sl_[s] = st.y;
    M = fmaxf(M, st.x);
  }
  for (int s = DCU; s < a.nsplit; ++s)
    M = fmaxf(M, a.stat[(base + (long)s * a.H) * 2]);
  float4 x[DCU][2];
#pragma unroll
  for (int s = 0; s < DCU; ++s) {
    if (s < a.nsplit) {
      part_ld8(a.part, base + (long)s * a.H, d0, x[s][0], x[s][1]);
    } else {
      x[s][0] = x[s][1] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
  }
  const int live_count = (int)(act_v < 0 ? 0 : (act_v > a.n ? a.n : act_v));
  bool live = token < live_count;
  if (a.loc) live = live && token < a.ln && loc_v > 0;
  const float sk = a.sink ? sk_raw * 1.4426950408889634f : -INFINITY;
  const float mf = fmaxf(M, sk);
  const float sf = (fabsf(mf) == INFINITY) ? 0.f : mf;
  float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float L = 0.f;
#pragma unroll
  for (int s = 0; s < DCU; ++s) {
    const float wgt = (sm[s] == -INFINITY || sl_[s] <= 0.f) ? 0.f : sl_[s] * exp2f(sm[s] - sf);
    L += wgt;
    o[0] += wgt * x[s][0].x;
    o[1] += wgt * x[s][0].y;
    o[2] += wgt * x[s][0].z;
    o[3] += wgt * x[s][0].w;
    o[4] += wgt * x[s][1].x;
    o[5] += wgt * x[s][1].y;
    o[6] += wgt * x[s][1].z;
    o[7] += wgt * x[s][1].w;
  }
  for (int s = DCU; s < a.nsplit; ++s) {
    const long i = base + (long)s * a.H;
    const float m = a.stat[i * 2], l = a.stat[i * 2 + 1];
    const float wgt = (m == -INFINITY || l <= 0.f) ? 0.f : l * exp2f(m - sf);
    L += wgt;
    float4 x0, x1;
    part_ld8(a.part, i, d0, x0, x1);
    o[0] += wgt * x0.x;
    o[1] += wgt * x0.y;
    o[2] += wgt * x0.z;
    o[3] += wgt * x0.w;
    o[4] += wgt * x1.x;
    o[5] += wgt * x1.y;
    o[6] += wgt * x1.z;
    o[7] += wgt * x1.w;
  }
  bool keep = live;
  if (a.sink) {
    L += exp2f(sk - sf);
    keep = keep && sk != INFINITY;
  }
  const float inv = (keep && L > 0.f) ? 1.f / L : 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j)
    o[j] *= inv;
  uint32_t v[4];
  if (a.freqs) {
    const long pos = live ? pos_v : -1;
    if (pos < 0 || pos >= a.fn) {
#pragma unroll
      for (int j = 0; j < 8; ++j)
        o[j] = 0.f;
    } else if (d0 >= 448 && !a.rot_done) {
      const float* fr = a.freqs + pos * a.fs + (d0 - 448);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float e = __uint_as_float(__builtin_bit_cast(uint16_t, (__bf16)o[2 * j]) << 16);
        const float od = __uint_as_float(__builtin_bit_cast(uint16_t, (__bf16)o[2 * j + 1]) << 16);
        const float cs = fr[2 * j], sn = fr[2 * j + 1];
        o[2 * j] = fmaf(e, cs, od * sn);
        o[2 * j + 1] = fmaf(od, cs, (-e) * sn);
      }
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const v2bf rr = {(__bf16)o[2 * j], (__bf16)o[2 * j + 1]};
    v[j] = __builtin_bit_cast(uint32_t, rr);
  }
  *(uint4*)(a.out + (long)token * a.os + (long)head * a.oh + d0) = make_uint4(v[0], v[1], v[2], v[3]);
}

}  // namespace dsv41_mxfp4_attention

struct DSV41MXFP4AttentionKernel {
  using TensorView = tvm::ffi::TensorView;
  using OptionalTensor = tvm::ffi::Optional<tvm::ffi::TensorView>;

  // Absent optional inputs are null pointers; the kernels test them on device.
  static void prefill(
      const TensorView q,
      const TensorView raw0,
      const TensorView idx0,
      const TensorView len0,
      const TensorView raw1,
      const TensorView idx1,
      const TensorView len1,
      const bool has_extra,
      const OptionalTensor sink,
      const OptionalTensor active,
      const OptionalTensor loc,
      const int64_t live_rows,
      const OptionalTensor freqs,
      const OptionalTensor pos,
      const TensorView out,
      const double softmax_scale,
      const int64_t nsplit,
      const OptionalTensor part,
      const OptionalTensor stat) {
    using namespace dsv41_mxfp4_attention;
    Args a = make_args(
        q, raw0, idx0, len0, raw1, idx1, len1, has_extra, sink, active, loc, live_rows, freqs, pos, out, softmax_scale);
    if (a.n == 0) return;
    const dim3 grid(a.n, (a.H + 15) / 16, 1);
    if (nsplit <= 1) {
      host::LaunchKernel(grid, 256, q.device())(dsv41_mx_prefill<false>, a);
      return;
    }
    set_split(a, nsplit, part, stat);
    host::LaunchKernel(dim3(a.n, (a.H + 15) / 16, a.nsplit), 256, q.device())(dsv41_mx_prefill<true>, a);
    launch_combine(a, q);
  }

  static void decode(
      const TensorView q,
      const TensorView raw0,
      const TensorView idx0,
      const TensorView len0,
      const TensorView raw1,
      const TensorView idx1,
      const TensorView len1,
      const bool has_extra,
      const OptionalTensor sink,
      const OptionalTensor active,
      const OptionalTensor loc,
      const int64_t live_rows,
      const OptionalTensor freqs,
      const OptionalTensor pos,
      const TensorView out,
      const double softmax_scale,
      const int64_t nsplit,
      const OptionalTensor part,
      const OptionalTensor stat) {
    using namespace dsv41_mxfp4_attention;
    Args a = make_args(
        q, raw0, idx0, len0, raw1, idx1, len1, has_extra, sink, active, loc, live_rows, freqs, pos, out, softmax_scale);
    if (a.n == 0) return;
    const dim3 grid(a.n, (a.H + 15) / 16, 1);
    if (nsplit <= 1) {
      // SWA-only rows keep both 64-key tiles of the window in flight.
      if (has_extra) {
        host::LaunchKernel(grid, 256, q.device())(dsv41_mx_decode<false, 1>, a);
      } else {
        host::LaunchKernel(grid, 256, q.device())(dsv41_mx_decode<false, 2>, a);
      }
      return;
    }
    set_split(a, nsplit, part, stat);
    a.rot_done = 1;  // the split epilogue applies the inverse RoPE
    host::LaunchKernel(dim3(a.n, (a.H + 15) / 16, a.nsplit), 256, q.device())(dsv41_mx_decode<true, 1>, a);
    launch_combine(a, q);
  }

 private:
  template <typename T>
  static auto ptr(const OptionalTensor& t) -> T* {
    return t.has_value() && t.value().numel() ? static_cast<T*>(t.value().data_ptr()) : nullptr;
  }

  static auto is_i64(const TensorView& t) -> int {
    return host::is_type<int64_t>(t.dtype());
  }

  static auto is_i64(const OptionalTensor& t) -> int {
    return t.has_value() && t.value().numel() && is_i64(t.value());
  }

  static auto make_args(
      const TensorView& q,
      const TensorView& raw0,
      const TensorView& idx0,
      const TensorView& len0,
      const TensorView& raw1,
      const TensorView& idx1,
      const TensorView& len1,
      const bool has_extra,
      const OptionalTensor& sink,
      const OptionalTensor& active,
      const OptionalTensor& loc,
      const int64_t live_rows,
      const OptionalTensor& freqs,
      const OptionalTensor& pos,
      const TensorView& out,
      const double softmax_scale) -> dsv41_mxfp4_attention::Args {
    dsv41_mxfp4_attention::Args a;
    host::RuntimeCheck(
        reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 && q.stride(1) % 8 == 0 && q.stride(0) % 8 == 0,
        "MXFP4 attention queries must be 16-byte aligned");
    host::RuntimeCheck(
        reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0 && out.stride(1) % 8 == 0 && out.stride(0) % 8 == 0,
        "MXFP4 attention output must be 16-byte aligned");
    if (freqs.has_value()) {
      host::RuntimeCheck(
          reinterpret_cast<uintptr_t>(freqs.value().data_ptr()) % 16 == 0 && freqs.value().stride(0) % 4 == 0,
          "MXFP4 inverse RoPE frequencies must be 16-byte aligned");
    }
    a.q = static_cast<const uint16_t*>(q.data_ptr());
    a.qs = q.stride(0);
    a.qh = q.stride(1);
    a.raw0 = static_cast<const uint8_t*>(raw0.data_ptr());
    a.rs0 = raw0.stride(0);
    a.cap0 = static_cast<int>(raw0.size(0));
    a.idx0 = static_cast<const char*>(idx0.data_ptr());
    a.is0 = idx0.stride(0);
    a.width0 = static_cast<int>(idx0.size(1));
    a.len0 = static_cast<const char*>(len0.data_ptr());
    a.ls0 = len0.stride(0);
    a.raw1 = static_cast<const uint8_t*>(raw1.data_ptr());
    a.rs1 = raw1.stride(0);
    a.cap1 = static_cast<int>(raw1.size(0));
    a.idx1 = static_cast<const char*>(idx1.data_ptr());
    a.is1 = idx1.stride(0);
    a.width1 = static_cast<int>(idx1.size(1));
    a.len1 = static_cast<const char*>(len1.data_ptr());
    a.ls1 = len1.stride(0);
    a.has_extra = has_extra ? 1 : 0;
    a.sink = ptr<const float>(sink);
    a.active = ptr<const char>(active);
    a.loc = ptr<const char>(loc);
    a.ln = static_cast<int>(live_rows);
    a.freqs = ptr<const float>(freqs);
    a.fs = a.freqs ? freqs.value().stride(0) : 0;
    a.fn = a.freqs ? static_cast<int>(freqs.value().size(0)) : 0;
    a.pos = ptr<const char>(pos);
    a.out = static_cast<uint16_t*>(out.data_ptr());
    a.os = out.stride(0);
    a.oh = out.stride(1);
    a.n = static_cast<int>(q.size(0));
    a.H = static_cast<int>(q.size(1));
    a.sm2 = static_cast<float>(softmax_scale * 1.4426950408889634);
    a.idx64_0 = is_i64(idx0);
    a.idx64_1 = is_i64(idx1);
    a.len64_0 = is_i64(len0);
    a.len64_1 = is_i64(len1);
    a.act64 = is_i64(active);
    a.loc64 = is_i64(loc);
    a.pos64 = is_i64(pos);
    a.part = nullptr;
    a.stat = nullptr;
    a.nsplit = 1;
    a.rot_done = 0;
    return a;
  }

  static void set_split(
      dsv41_mxfp4_attention::Args& a, const int64_t nsplit, const OptionalTensor& part, const OptionalTensor& stat) {
    host::RuntimeCheck(part.has_value() && stat.has_value(), "split attention requires part and stat buffers");
    a.nsplit = static_cast<int>(nsplit);
    a.part = static_cast<float*>(part.value().data_ptr());
    a.stat = static_cast<float*>(stat.value().data_ptr());
  }

  static void launch_combine(const dsv41_mxfp4_attention::Args& a, const TensorView& q) {
    using namespace dsv41_mxfp4_attention;
    host::LaunchKernel launch(dim3(a.n, a.H, 1), 64, q.device());
    if (a.nsplit <= 4) {
      launch(dsv41_mx_combine<4>, a);
    } else if (a.nsplit <= 10) {
      launch(dsv41_mx_combine<10>, a);
    } else {
      launch(dsv41_mx_combine<16>, a);
    }
  }
};

}  // namespace sglang
