/// GLM-5.3 native MXFP4 KV-cache sparse MLA attention for gfx950 (MI350X / MI355X).
///
/// The NoPE cache is read as packed E2M1 payload + UE8M0 block32 scales; RoPE stays BF16.
/// No cache-wide dequantized workspace and no FP8 mirror are created.
///   QK : v_mfma_scale_f32_16x16x128_f8f6f4 with Q as two residual e4m3 terms (block32 UE8M0 scales,
///        quantized inside the kernel) times the packed E2M1 key payload with its cache scale.
///   RoPE: v_mfma_f32_16x16x32_bf16 (exact BF16).
///   PV : ds_read_b64_tr_b4 transposes 4-bit V in LDS, v_cvt_scalef32_pk_f16_fp4 decodes with the exact
///        per-key scale into FP16, FP16 MFMA with P in FP16 (the NP template parameter can add a second, residual
///        FP16 term; every launch uses NP = 1). FP16 keeps 3 more mantissa bits than BF16; this is what holds the
///        FP64 error bounds at 64k-300k context. Exact as long as a decoded V element stays below the FP16 range
///        (|v| < 65504, i.e. block scale exponent < 2^13 for E2M1 max 6). Split-K partials are rounded to BF16
///        before the merge, so a split plan differs from an unsplit one by up to about 2^-9 relative.
/// Kernels:
///   glm53_mx_prefill     4-wave prefill kernel (64-key blocks, LDS-DMA double buffer), optional split-K.
///   glm53_mx_decode_split decode kernel (target decode and NextN draft decode; split-K over the query's key blocks).
///   glm53_mx_prefill_long unsplit prefill kernel (single K/V buffer, 4 blocks/CU); default prefill path.
///   glm53_mx_merge       split-K merge of BF16 unnormalized lane-order partials (FP32 statistics).
/// Block order: split launches with 8 <= n <= 128 queries use an
/// XCD-affine 1D grid (AFF=true): workgroup i runs on XCD i % 8, so all splits and merge blocks of query t sit on
/// XCD t % 8 and exchange partials through one L2. Other launches keep the plain (token, split) 2D grid.

#pragma once

#ifndef USE_ROCM
#error "mxfp4_sparse_mla.cuh targets gfx950; it uses MI355 scaled MFMA and FP4 conversion instructions"
#endif

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <hip/hip_runtime.h>
#include <tvm/ffi/container/tensor.h>

#include <stdint.h>
#include <type_traits>

namespace sglang {

namespace dsa_gfx950::mxfp4_sparse_mla {

typedef int v8i __attribute__((ext_vector_type(8)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef __bf16 v8bf __attribute__((ext_vector_type(8)));
typedef __bf16 v2bf __attribute__((ext_vector_type(2)));
typedef int v2i __attribute__((ext_vector_type(2)));
union U8BF {
  v8bf v;
  uint32_t u[4];
  uint4 q;
};
typedef _Float16 v8h __attribute__((ext_vector_type(8)));
typedef _Float16 v2h __attribute__((ext_vector_type(2)));
union U8H {
  v8h v;
  uint32_t u[4];
  uint4 q;
};

__device__ __forceinline__ uint16_t f2bf(float f) {
  uint32_t u = __float_as_uint(f);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}
__device__ __forceinline__ float bf2f(uint16_t b) {
  return __uint_as_float(((uint32_t)b) << 16);
}

typedef uint32_t v4u __attribute__((ext_vector_type(4)));
typedef float v2f __attribute__((ext_vector_type(2)));
#define AS3(p) ((__attribute__((address_space(3))) void*)(p))
__device__ __forceinline__ void st_sys128(void* p, v4u v) {
  asm volatile("global_store_dwordx4 %0, %1, off sc1" ::"v"(p), "v"(v) : "memory");
}
__device__ __forceinline__ v4u ld_sys128(const void* p) {
  v4u r;
  asm volatile("global_load_dwordx4 %0, %1, off sc1" : "=v"(r) : "v"(p) : "memory");
  return r;
}
__device__ __forceinline__ v2f ld_sys64f(const float* p) {
  v2f r;
  asm volatile("global_load_dwordx2 %0, %1, off sc1" : "=v"(r) : "v"(p) : "memory");
  return r;
}
__device__ __forceinline__ void st_sys64f(float* p, v2f v) {
  asm volatile("global_store_dwordx2 %0, %1, off sc1" ::"v"(p), "v"(v) : "memory");
}
__device__ __forceinline__ v4u ldg128_nc(const void* p) {
  v4u r;
  asm volatile("global_load_dwordx4 %0, %1, off" : "=v"(r) : "v"(p));
  return r;
}
__device__ __forceinline__ void dma16_nc(const void* g, const void* lds) {
  const uint32_t a =
      __builtin_amdgcn_readfirstlane((uint32_t)(uintptr_t)(const __attribute__((address_space(3))) void*)lds);
  asm volatile("s_mov_b32 m0, %1\n\ts_nop 0\n\tglobal_load_lds_dwordx4 %0, off" ::"v"(g), "s"(a) : "m0");
}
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
typedef unsigned short v2u16 __attribute__((ext_vector_type(2)));
// v_cvt_scalef32_pk_f16_fp4 of byte `sel` (compile-time) of w; only the exponent field of `scale` is used.
__device__ __forceinline__ uint32_t cvt4(uint32_t w, float scale, int sel) {
  v2h r;
  if (sel == 0)
    r = __builtin_amdgcn_cvt_scalef32_pk_f16_fp4(w, scale, 0);
  else if (sel == 1)
    r = __builtin_amdgcn_cvt_scalef32_pk_f16_fp4(w, scale, 1);
  else if (sel == 2)
    r = __builtin_amdgcn_cvt_scalef32_pk_f16_fp4(w, scale, 2);
  else
    r = __builtin_amdgcn_cvt_scalef32_pk_f16_fp4(w, scale, 3);
  return __builtin_bit_cast(uint32_t, r);
}
// a * b + c for a, b < 2^24 (v_mad_u32_u24, full rate; the masks only tell the backend the operand width).
__device__ __forceinline__ uint32_t umad24(uint32_t a, uint32_t b, uint32_t c) {
  return (a & 0xFFFFFFu) * (b & 0xFFFFFFu) + c;
}
__device__ __forceinline__ uint32_t umin32(uint32_t a, uint32_t b) {
  return a < b ? a : b;
}
__device__ __forceinline__ v2i dstr4(uint32_t a) {
  v2i r;
  asm volatile("ds_read_b64_tr_b4 %0, %1" : "=v"(r) : "v"(a));
  return r;
}
// glm53_mx_prefill helper: store 4 FP16 probabilities (keys 4g..4g+3 of one head) into the P tile(s).
template <int NP>
__device__ __forceinline__ void pf_put_p(_Float16* dst, const float (&p)[4]) {
  const v2h h0 = {(_Float16)p[0], (_Float16)p[1]}, h1 = {(_Float16)p[2], (_Float16)p[3]};
  *(uint2*)dst = make_uint2(__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1));
  if (NP > 1) {
    const v2h l0 = {(_Float16)(p[0] - (float)h0[0]), (_Float16)(p[1] - (float)h0[1])};
    const v2h l1 = {(_Float16)(p[2] - (float)h1[0]), (_Float16)(p[3] - (float)h1[1])};
    *(uint2*)(dst + 16 * 72) = make_uint2(__builtin_bit_cast(uint32_t, l0), __builtin_bit_cast(uint32_t, l1));
  }
}

// Split-K prefill (target verify, draft extend and small prefill batches; merged by glm53_mx_merge).
// Same block math as glm53_mx_prefill_long, bit for bit: S^T QK (K = A operand, Q = B operand), wave-local
// lazy softmax with a block-uniform grow flag, FP16 P tile, perm-free PV on pair-scale decode words, and the
// de-duplicated scale gather. A split owns only a few (2-5) key blocks whose data is cold in L2, so the block
// keeps two K/V buffers and the prologue loads the indices of the first two blocks together and issues both
// gathers at once (the second gather overlaps the first instead of following it). The split's trim scan is
// issued with those index loads (no dependent probe of the last index). Q fragments stay in registers
// (2 blocks/CU).
template <bool HAS_SINK, int NP, bool SPLIT, int AFF = 0>
__global__ __launch_bounds__(256, 2) void glm53_mx_prefill(
    const uint16_t* __restrict__ Q,
    const uint16_t* __restrict__ QR,
    const uint8_t* __restrict__ PAY,
    const uint8_t* __restrict__ SC,
    const uint16_t* __restrict__ ROPE,
    const int* __restrict__ IDX,
    const float* __restrict__ SINK,
    uint16_t* __restrict__ OUT,
    long qt,
    long qh,
    long rt,
    long rh,
    long ps,
    long ss,
    long rs,
    long it,
    long out_t,
    long oh,
    int capacity,
    int topk_all,
    float sm2,
    int nsplit,
    uint16_t* __restrict__ PART,
    float* __restrict__ STAT,
    int ntok) {
  // One scalar round trip for the kernel arguments (all needed): materialize them before the early exit,
  // which would otherwise split the argument loads into two dependent round trips.
  asm volatile(
      "" ::"s"(Q),
      "s"(QR),
      "s"(PAY),
      "s"(SC),
      "s"(ROPE),
      "s"(IDX),
      "s"(qt),
      "s"(qh),
      "s"(rt),
      "s"(rh),
      "s"(ps),
      "s"(ss),
      "s"(rs),
      "s"(it),
      "s"(capacity),
      "s"(topk_all),
      "s"(sm2));
  if (SPLIT) asm volatile("" ::"s"(PART), "s"(STAT));
  int split, token;
  {
    if (AFF) {
      // XCD-affine (workgroup i runs on XCD i % 8): runs of AFF consecutive queries and all their splits on
      // one XCD (run r on XCD r % 8). Split partials then stay in one L2 for the merge, and with AFF = 2 / 4
      // the verify rows of one request (which share most of their indices) gather through one L2.
      const int x_ = blockIdx.x & 7, k_ = blockIdx.x >> 3, r_ = k_ / nsplit;
      split = k_ - r_ * nsplit;
      token = ((r_ / AFF) * 8 + x_) * AFF + (r_ % AFF);
      if (token >= ntok) return;
    } else {
      split = blockIdx.y;
      token = blockIdx.x;
    }
  }
  const int T = threadIdx.x, w = T >> 6, L = T & 63, g = L >> 4, c = L & 15;
  int nbk = topk_all >> 6;
  if (!SPLIT && nsplit == 1) {
    // Unsplit launch (not used by the launcher: unsplit prefill runs glm53_mx_prefill_long): key blocks
    // after the last valid index hold only padding, so stop at the last valid block.
    const int last_ = IDX[(long)token * it + topk_all - 1];
    if (!(last_ >= 0 && last_ < capacity)) {
      __shared__ int s_last;
      if (T == 0) s_last = -1;
      __syncthreads();
      const int* row_all = IDX + (long)token * it;
      int lv = -1;
      for (int j = T; j < topk_all; j += 256) {
        const int v = row_all[j];
        if (v >= 0 && v < capacity) lv = j;
      }
      lv = max(lv, __shfl_xor(lv, 32));
      lv = max(lv, __shfl_xor(lv, 16));
      lv = max(lv, __shfl_xor(lv, 8));
      lv = max(lv, __shfl_xor(lv, 4));
      lv = max(lv, __shfl_xor(lv, 2));
      lv = max(lv, __shfl_xor(lv, 1));
      if (L == 0 && lv >= 0) atomicMax(&s_last, lv);
      __syncthreads();
      nbk = max((s_last + 64) >> 6, 1);
    }
  }
  const int kb0 = (split * nbk) / nsplit, kb1 = ((split + 1) * nbk) / nsplit;
  const int topk = (kb1 - kb0) << 6;  // key range of this block
  // q8 (Q e4m3 terms) is live only in the prologue (the fragments are read into registers); the epilogue
  // stages 16 heads there at the bank-conflict-free pitch of 520 BF16. qsc is read into registers before the
  // loop, so it aliases the P tile. scr / kokb follow the K/V buffer; sct rows 4w..4w+3 are private to wave w.
  __shared__ __attribute__((aligned(16))) uint8_t q8[2][16][528];
  __shared__ __attribute__((aligned(16))) uint8_t kv[2][64][256];
  __shared__ __attribute__((aligned(16))) uint32_t sct[16][64];       // [fb][key]: S / R pair words
  __shared__ __attribute__((aligned(16))) uint8_t scr[2][64][16];     // [buf][key][fb]: raw UE8M0 bytes
  __shared__ __attribute__((aligned(16))) _Float16 pl_p[NP][16][72];  // P tile [head][key], FP16
  __shared__ __attribute__((aligned(16))) float pl_mx[16][4];         // per-head per-wave max / row sum
  __shared__ __attribute__((aligned(4))) uint8_t pl_need[4];          // per-wave "reference must grow" flag
  __shared__ __attribute__((aligned(16))) uint8_t kokb[2][64][4];     // [buf][key][j]: blocks 4j..4j+3 valid
  uint8_t (&qsc)[2][16][16] = *reinterpret_cast<uint8_t (*)[2][16][16]>(&pl_p[0][0][0]);
  uint16_t* const stg_ = (uint16_t*)&q8[0][0][0];

  // Index rows of the first two key blocks and Q: independent loads, issued together. All prologue loads are
  // unconditional (block numbers clamped to the split), so the compiler's wait counts do not depend on the path.
  const int* irow = IDX + (long)token * it + (long)kb0 * 64;
  const uint8_t* ROPEB = (const uint8_t*)ROPE;
  const int ipo = 16 * w + g, irno = 16 * w + c, isco = 16 * w + (L >> 2);
  const int nbs = topk >> 6;  // key blocks of this split (>= 1)
  int ip[4], irn, isc, ip1[4], irn1, isc1;
  {
    const int* r1_ = irow + 64 * min(1, nbs - 1);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      ip[i] = irow[ipo + 4 * i];
    irn = irow[irno];
    isc = irow[isco];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      ip1[i] = r1_[ipo + 4 * i];
    irn1 = r1_[irno];
    isc1 = r1_[isco];
  }
  v4u qv[4];
  {
    const int hh = T >> 4, fb = T & 15;
    const uint16_t* src = Q + token * qt + (long)hh * qh + fb * 32;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      qv[j] = *(const v4u*)(src + 8 * j);
  }
  U8BF qra[2];
#pragma unroll
  for (int m = 0; m < 2; ++m)
    qra[m].q = *(const uint4*)(QR + token * rt + (long)c * rh + 32 * m + 8 * g);
  const uint32_t capu = (uint32_t)capacity;
  const uint32_t capm1 = capu > 0u ? capu - 1u : 0u;

  float mh = -INFINITY, lh = 0.f;
  v4f acc[8];
#pragma unroll
  for (int f = 0; f < 8; ++f)
    acc[f] = (v4f){0.f, 0.f, 0.f, 0.f};

  // Gather bookkeeping (as in glm53_mx_prefill_long): an index is valid iff (uint32_t)idx < capacity;
  // invalid entries are clamped to the last slot (their bytes are never used); 24-bit slot multiplies.
  const int wu = __builtin_amdgcn_readfirstlane(w);
  const uint32_t ps_u = (uint32_t)ps, ss_u = (uint32_t)ss, rs2_u = (uint32_t)(rs * 2);
  uint32_t lcoff[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    lcoff[i] = (uint32_t)((c ^ (4 * i + g)) * 16);  // swizzled 16 B chunk of key (4w + i) * 4 + g
  const uint32_t scoff = (uint32_t)(4 * (L & 3)), rpoff = (uint32_t)(g * 16);

  // Gather of one key block into K/V buffer buf_: payload by LDS DMA, RoPE chunks g and 4 + g of key 16w + c
  // straight to registers (rp_), one 4 B scale word per lane (key 16w + (L >> 2), blocks 4 (L & 3) .. +3).
#define GLM53_ISSUE(buf_, ip_, irn_, isc_, psc_, pok_, rp_)                                      \
  do {                                                                                           \
    pok_ = (uint32_t)(isc_) < capu;                                                              \
    psc_ = *(const uint32_t*)(SC + umad24(umin32((uint32_t)(isc_), capm1), ss_u, scoff));        \
    _Pragma("unroll") for (int i = 0; i < 4; ++i) {                                              \
      __builtin_amdgcn_global_load_lds(                                                          \
          const_cast<uint8_t*>(PAY + umad24(umin32((uint32_t)(ip_)[i], capm1), ps_u, lcoff[i])), \
          AS3(&kv[buf_][(4 * wu + i) * 4][0]),                                                   \
          16,                                                                                    \
          0,                                                                                     \
          0);                                                                                    \
    }                                                                                            \
    {                                                                                            \
      const uint8_t* rq_ = ROPEB + umad24(umin32((uint32_t)(irn_), capm1), rs2_u, rpoff);        \
      rp_[0] = *(const v4u*)(rq_);                                                               \
      rp_[1] = *(const v4u*)(rq_ + 64);                                                          \
    }                                                                                            \
  } while (0)
  // Raw scale bytes and valid flags of the block in buffer buf_: kokb[key][L & 3] = 1 iff the key index is
  // valid and the four UE8M0 bytes are not NaN (0xFF); the QK requires all four flags.
#define GLM53_STORE_SC(buf_, psc_, pok_)                                 \
  do {                                                                   \
    const uint32_t ffm_ = (0xFEFEFEFEu - (psc_)) & (psc_) & 0x80808080u; \
    kokb[buf_][isco][L & 3] = (uint8_t)((pok_) && ffm_ == 0u);           \
    *(uint32_t*)&scr[buf_][isco][scoff] = (psc_);                        \
  } while (0)
  // Wait for every outstanding global load (gathers + index registers) and tell the compiler so: the asm
  // takes the in-flight registers as operands, so no later use of them gets an extra (path-merged) wait.
#define GLM53_WAIT_ALL(psc_, rp_)   \
  asm volatile("s_waitcnt vmcnt(0)" \
               : "+v"(psc_),        \
                 "+v"(rp_[0]),      \
                 "+v"(rp_[1]),      \
                 "+v"(ip[0]),       \
                 "+v"(ip[1]),       \
                 "+v"(ip[2]),       \
                 "+v"(ip[3]),       \
                 "+v"(irn),         \
                 "+v"(isc)          \
               :                    \
               : "memory")

  uint32_t psc, pscN;
  bool pok, pokN;
  v4u rpf[2], rpfN[2];  // RoPE chunks of key 16w + c: current block / block in flight
  GLM53_ISSUE(0, ip, irn, isc, psc, pok, rpf);
  GLM53_ISSUE(1, ip1, irn1, isc1, pscN, pokN, rpfN);
  {  // Q -> two e4m3 terms, one 32-wide block per thread
    const int hh = T >> 4, fb = T & 15;
    float x[32];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v4u v = qv[j];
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
      // x * 2^(127 - code) and q * 2^(code - 127) as v_ldexp_f32 (exact power-of-two scalings, the same values
      // as the multiplies): packed multiplies by a broadcast scalar pair it with a neighbouring register, which
      // made this VALU wait (vmcnt) for the gathers issued just before.
      const int up = 127 - code, dn = code - 127;
#pragma unroll
      for (int j = 0; j < 32; j += 4) {
        int pk = __builtin_amdgcn_cvt_pk_fp8_f32(__builtin_ldexpf(x[j], up), __builtin_ldexpf(x[j + 1], up), 0, false);
        pk = __builtin_amdgcn_cvt_pk_fp8_f32(__builtin_ldexpf(x[j + 2], up), __builtin_ldexpf(x[j + 3], up), pk, true);
        *(int*)&q8[term][hh][fb * 32 + j] = pk;
        x[j] -= __builtin_ldexpf(__builtin_amdgcn_cvt_f32_fp8(pk, 0), dn);
        x[j + 1] -= __builtin_ldexpf(__builtin_amdgcn_cvt_f32_fp8(pk, 1), dn);
        x[j + 2] -= __builtin_ldexpf(__builtin_amdgcn_cvt_f32_fp8(pk, 2), dn);
        x[j + 3] -= __builtin_ldexpf(__builtin_amdgcn_cvt_f32_fp8(pk, 3), dn);
      }
      qsc[term][hh][fb] = (uint8_t)code;
    }
  }
  {  // indices of block 2 (clamped to the split), gathered at the end of block 0
    const int* r2_ = irow + 64 * min(2, nbs - 1);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      ip[i] = r2_[ipo + 4 * i];
    irn = r2_[irno];
    isc = r2_[isco];
  }
  // Raw barrier (q8 / qsc are visible after lgkmcnt(0)): __syncthreads() would also wait for the gathers.
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  // Q fragments (B operand of the S^T QK) and block scales (byte t = block 4t + g, selected by OPSEL_B).
  v8i qa[2][4];
  uint32_t qsp[2];
#pragma unroll
  for (int term = 0; term < 2; ++term) {
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const v4u a0 = *(const v4u*)&q8[term][c][t * 128 + 16 * g];
      const v4u a1 = *(const v4u*)&q8[term][c][t * 128 + 64 + 16 * g];
      qa[term][t] = (v8i){(int)a0.x, (int)a0.y, (int)a0.z, (int)a0.w, (int)a1.x, (int)a1.y, (int)a1.z, (int)a1.w};
    }
    qsp[term] = (uint32_t)qsc[term][c][g] | ((uint32_t)qsc[term][c][4 + g] << 8) |
                ((uint32_t)qsc[term][c][8 + g] << 16) | ((uint32_t)qsc[term][c][12 + g] << 24);
  }
  GLM53_WAIT_ALL(pscN, rpfN);
  asm volatile("" : "+v"(psc), "+v"(rpf[0]), "+v"(rpf[1]));
  GLM53_STORE_SC(0, psc, pok);
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

  // PV decode words (see glm53_mx_prefill_long / GLM53_PREP_SR): per key pair (2j, 2j+1) and 32-feature
  // block fb, S = m << 23 and R = f16(2^(e_even - m)) | f16(2^(e_odd - m)) << 16 with
  // m = max(min(e_even, e_odd), 104). Fast path iff every pair has e - m in [0, 7] (ballot); otherwise the
  // wave takes the exact two-pass fallback for the block.
  const uint32_t selE0 = (L & 1) ? 0x0C020C06u : 0x0C040C00u;  // even lane: blocks 0,1; odd lane: 2,3
  const uint32_t scwo = (uint32_t)(((4 * w + 2 * (L & 1)) * 64 + (L & ~7) + ((L >> 1) & 3)) * 4);
#define GLM53_PF_PREP_SR(raw_, okd_, badm_)                                                                \
  do { /* wave w: blocks 4w..4w+3 of key L (raw_) -> pair words of pair L >> 1 */                          \
    const bool ok = (okd_) == 0x01010101u;                                                                 \
    const uint32_t x_ = ok ? (raw_) : 0x7F7F7F7Fu;                                                         \
    const uint32_t xp_ = (uint32_t)__builtin_amdgcn_mov_dpp((int)x_, 0xB1, 0xF, 0xF, false);               \
    const uint32_t y_ = ok ? x_ : xp_;                                                                     \
    const uint32_t yp_ = (uint32_t)__builtin_amdgcn_mov_dpp((int)y_, 0xB1, 0xF, 0xF, false);               \
    uint32_t bad_ = 0u;                                                                                    \
    uint2 sr_[2];                                                                                          \
    _Pragma("unroll") for (int b = 0; b < 2; ++b) {                                                        \
      const v2u16 E_ = __builtin_bit_cast(v2u16, __builtin_amdgcn_perm(yp_, y_, selE0 + 0x10001u * b));    \
      const v2u16 M_ = __builtin_elementwise_max(__builtin_elementwise_min(E_, E_.yx), (v2u16){104, 104}); \
      const uint32_t D_ = __builtin_bit_cast(uint32_t, (v2u16)(E_ - M_));                                  \
      bad_ |= D_;                                                                                          \
      sr_[b].y = (D_ << 10) + 0x3C003C00u;                                                                 \
      sr_[b].x = __builtin_bit_cast(uint32_t, M_) << 23;                                                   \
    }                                                                                                      \
    badm_ = __builtin_amdgcn_ballot_w64((bad_ & 0xFFF8FFF8u) != 0u);                                       \
    uint32_t* sw_ = (uint32_t*)((uint8_t*)&sct[0][0] + scwo);                                              \
    sw_[0] = sr_[0].x;                                                                                     \
    sw_[4] = sr_[0].y;                                                                                     \
    sw_[64] = sr_[1].x;                                                                                    \
    sw_[68] = sr_[1].y;                                                                                    \
  } while (0)
  // Fallback (rare, wave-uniform): pass 0 decodes every pair at the even key's exponent with R = (2^r, 0),
  // pass 1 at the odd key's with R = (0, 2^r); exponent clamped to 140, excess r = min(e - 140, 7) moved to P.
#define GLM53_PF_FALLBACK_ROWS(buf_, pass_)                                                   \
  do {                                                                                        \
    uint32_t* fw_ = (uint32_t*)((uint8_t*)&sct[0][0] + scwo);                                 \
    _Pragma("unroll") for (int b = 0; b < 2; ++b) {                                           \
      const int fk_ = (L & ~1) + (pass_), fb_ = 4 * w + 2 * (L & 1) + b;                      \
      const uint32_t fkd_ = *(const uint32_t*)&kokb[buf_][fk_][0], fe_ = scr[buf_][fk_][fb_]; \
      const uint32_t e_ = fkd_ == 0x01010101u ? fe_ : 127u;                                   \
      const uint32_t ec_ = umin32(e_, 140u), r_ = umin32(e_ - ec_, 7u);                       \
      fw_[64 * b] = ec_ << 23;                                                                \
      fw_[64 * b + 4] = ((r_ + 15u) << 10) << ((pass_) ? 16 : 0);                             \
    }                                                                                         \
  } while (0)

  const int trkey = 8 * g + (c & 7), trsw = trkey & 15;
  const uint32_t trbase0 = ldsaddr(&kv[0][trkey][0]) + (uint32_t)((c >> 3) * 8);
  float msafe = 0.f;  // (mh == -inf) ? 0 : mh, the row-uniform exp reference
  bool first = true;  // no block with a usable key processed yet (block-uniform)
  int buf = 0;
#pragma unroll 1
  for (int kb = 0; kb < topk; kb += 64) {
    // PV prep inputs: raw exponents of key L, blocks 4w..4w+3, and its valid flags.
    const uint32_t prraw = *(const uint32_t*)&scr[buf][L][4 * w];
    const uint32_t prok = *(const uint32_t*)&kokb[buf][L][0];
    // A block without any usable key (padding; e.g. the padded tail of a short row) contributes exactly
    // nothing: skip it (block-uniform: every wave reads the 64 flags of the block).
    if (__builtin_amdgcn_ballot_w64(prok == 0x01010101u) != 0ull) {
      float x[4];
      {  // S^T for keys 16w + 4g + r (rows) x heads c (cols): K is the A operand, Q the B operand
        const int n = 16 * w + c;
        v4f s = {0.f, 0.f, 0.f, 0.f};
        v4u kwa[4], rba[2];
#pragma unroll
        for (int t = 0; t < 4; ++t)
          kwa[t] = ds128(ldsaddr(&kv[buf][n][((4 * t + g) ^ (n & 15)) * 16]));
#pragma unroll
        for (int m = 0; m < 2; ++m)
          rba[m] = rpf[m];
        asm volatile("s_waitcnt lgkmcnt(0)"
                     : "+v"(kwa[0]), "+v"(kwa[1]), "+v"(kwa[2]), "+v"(kwa[3]), "+v"(rba[0]), "+v"(rba[1])::"memory");
#define GLM53_PF_QKT(t)                                                                                        \
  do {                                                                                                         \
    const v4u kw = kwa[t];                                                                                     \
    v8i b = {(int)kw.x, (int)kw.y, (int)kw.z, (int)kw.w, 0, 0, 0, 0};                                          \
    const int sb = scr[buf][n][(t) * 4 + g]; /* exact UE8M0 exponent of key n, block 4t + g */                 \
    _Pragma("unroll") for (int term = 0; term < 2; ++term) s =                                                 \
        __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(b, qa[term][t], s, 4, 0, 0, sb, (t), (int)qsp[term]); \
  } while (0)
        GLM53_PF_QKT(0);
        GLM53_PF_QKT(1);
        GLM53_PF_QKT(2);
        GLM53_PF_QKT(3);
#undef GLM53_PF_QKT
#pragma unroll
        for (int m = 0; m < 2; ++m) {
          U8BF rb;
          rb.q = make_uint4(rba[m].x, rba[m].y, rba[m].z, rba[m].w);
          s = __builtin_amdgcn_mfma_f32_16x16x32_bf16(rb.v, qra[m].v, s, 0, 0, 0);
        }
        const v4u okw = *(const v4u*)&kokb[buf][16 * w + 4 * g][0];
#pragma unroll
        for (int r = 0; r < 4; ++r)
          x[r] = okw[r] == 0x01010101u ? s[r] * sm2 : -INFINITY;
      }
      uint64_t badm;  // wave ballot (SGPR): != 0 -> exact two-pass fallback for this block
      GLM53_PF_PREP_SR(prraw, prok, badm);
      if (__builtin_expect(badm != 0ull, 0)) GLM53_PF_FALLBACK_ROWS(buf, 0);
      // Each wave exps only its own 16 keys x 16 heads against the row-uniform reference and publishes P
      // (FP16) to LDS for all waves. A wave whose tile exceeds mh + 8 raises a flag; then (block-uniform)
      // the per-head maxima of the 4 waves are exchanged, the reference grows and P is recomputed.
      const float mx = fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3]));
      float p[4];
      // The first block with a usable key always takes the reference-growing path (mh = -inf; it is the same
      // arithmetic even if no head grows), so it skips the flag exchange and its barrier.
      bool growp = first;
      if (!first) {
        const bool needw = __builtin_amdgcn_ballot_w64(mx > mh + 8.f) != 0ull;
#pragma unroll
        for (int r = 0; r < 4; ++r)
          p[r] = __builtin_amdgcn_exp2f(x[r] - msafe);
        pf_put_p<NP>(&pl_p[0][c][16 * w + 4 * g], p);
        if (L == 0) pl_need[w] = (uint8_t)needw;
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
        growp = __builtin_amdgcn_readfirstlane(*(const uint32_t*)&pl_need[0]) != 0u;  // block-uniform
      }
      first = false;
      float al = 1.f;
      if (growp) {
        const float mw = xmax32(xmax16(mx));
        if (g == 0) pl_mx[c][w] = mw;
        __syncthreads();
        const float4 m4 = *(const float4*)&pl_mx[c][0];
        const float mr = fmaxf(fmaxf(m4.x, m4.y), fmaxf(m4.z, m4.w));
        const bool grow = mr > mh + 8.f;
        const float mn = grow ? mr : mh;
        const float safe = (mn == -INFINITY) ? 0.f : mn;
        al = grow ? ((mh == -INFINITY) ? 0.f : exp2f(mh - safe)) : 1.f;
        mh = mn;
        msafe = safe;
#pragma unroll
        for (int r = 0; r < 4; ++r)
          p[r] = __builtin_amdgcn_exp2f(x[r] - safe);
        pf_put_p<NP>(&pl_p[0][c][16 * w + 4 * g], p);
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
        __syncthreads();
      }
      lh = lh * al + ((p[0] + p[1]) + (p[2] + p[3]));  // per-lane partial (head c, 4 keys); reduced after the loop
      // PV without v_perm (see glm53_mx_prefill_long): ds_read_b64_tr_b4 rows key 8g + (r & 7), feature half
      // r >> 3; one v_cvt_scalef32_pk_f16_fp4 per key pair at the pair scale S, 2^(e - m) folded into FP16 P.
      const uint32_t trbase = trbase0 + (uint32_t)buf * (uint32_t)sizeof(kv[0]);
      auto pv_pass = [&]() {
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          U8H pa[NP];
#pragma unroll
          for (int tt = 0; tt < NP; ++tt)
            pa[tt].q = *(const uint4*)&pl_p[tt][c][32 * kk + 8 * g];
          // ds_read_b64_tr_b4 as asm: the compiler cannot tell that it never reads the buffer that the next
          // block's LDS DMA is filling, and would otherwise wait for that gather (vmcnt) right here.
          v2i tra[4];
#pragma unroll
          for (int q = 0; q < 4; ++q)
            tra[q] = dstr4(trbase + (uint32_t)(kk * 32 * 256) + (uint32_t)(((4 * w + q) ^ trsw) * 16));
          asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(tra[0]), "+v"(tra[1]), "+v"(tra[2]), "+v"(tra[3])::"memory");
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const int fp = 4 * w + q;
            const uint32_t tx = (uint32_t)tra[q].x, ty = (uint32_t)tra[q].y;
            const uint4 w0 = *(const uint4*)&sct[fp][32 * kk + 8 * g];      // S0 S1 S2 S3
            const uint4 w1 = *(const uint4*)&sct[fp][32 * kk + 8 * g + 4];  // R0 R1 R2 R3
            const uint32_t S[4] = {w0.x, w0.y, w0.z, w0.w};
            const uint32_t R[4] = {w1.x, w1.y, w1.z, w1.w};
            U8H b0, b1, ps[NP];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const float sf = __uint_as_float(S[j]);
              b0.u[j] = cvt4(tx, sf, j);
              b1.u[j] = cvt4(ty, sf, j);
#pragma unroll
              for (int tt = 0; tt < NP; ++tt)
                ps[tt].u[j] =
                    __builtin_bit_cast(uint32_t, __builtin_bit_cast(v2h, pa[tt].u[j]) * __builtin_bit_cast(v2h, R[j]));
            }
#pragma unroll
            for (int tt = 0; tt < NP; ++tt) {
              acc[2 * q] = __builtin_amdgcn_mfma_f32_16x16x32_f16(ps[tt].v, b0.v, acc[2 * q], 0, 0, 0);
              acc[2 * q + 1] = __builtin_amdgcn_mfma_f32_16x16x32_f16(ps[tt].v, b1.v, acc[2 * q + 1], 0, 0, 0);
            }
          }
        }
      };
      pv_pass();
      if (__builtin_expect(badm != 0ull, 0)) {
        GLM53_PF_FALLBACK_ROWS(buf, 1);
        pv_pass();
      }
    }  // block has usable keys
    // Block kb + 64 (in flight since the end of block kb - 64, or since the prologue) lands in the other
    // buffer; its scale tile is published before the barrier. After the barrier every wave is done with
    // this buffer, which then receives block kb + 128.
    const bool more = kb + 64 < topk;
    if (more) {
      GLM53_WAIT_ALL(pscN, rpfN);
      GLM53_STORE_SC(buf ^ 1, pscN, pokN);
      rpf[0] = rpfN[0];
      rpf[1] = rpfN[1];
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    if (kb + 128 < topk) {
      GLM53_ISSUE(buf, ip, irn, isc, pscN, pokN, rpfN);
      if (kb + 192 < topk) {
        const int* inx_ = irow + kb + 192;
#pragma unroll
        for (int i = 0; i < 4; ++i)
          ip[i] = inx_[ipo + 4 * i];
        irn = inx_[irno];
        isc = inx_[isco];
      }
    }
    buf ^= 1;
  }
#undef GLM53_PF_PREP_SR
#undef GLM53_PF_FALLBACK_ROWS
#undef GLM53_ISSUE
#undef GLM53_STORE_SC
#undef GLM53_WAIT_ALL
  lh = xsum32(xsum16(lh));  // head c, this wave's keys
  if (SPLIT) {
    // Split partial in lane order (read by glm53_mx_merge): the UNNORMALIZED accumulators, BF16, written
    // straight from registers. Row element ((head * 4 + w) * 16 + c) * 8 + f holds feature 128 w + 16 f + c of
    // head; lane (w, g, c) owns heads 4g .. 4g+3 and writes one 16 B chunk per head. No LDS staging, no
    // barrier before the stores; only the row sum l needs the 4-wave reduction (wave 0 publishes (m, l)).
    const long row = (long)token * nsplit + split;
    uint16_t* const prow = PART + row * (16 * 512) + (w * 16 + c) * 8;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      v4u pk;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const v2bf b = {(__bf16)acc[2 * j][r], (__bf16)acc[2 * j + 1][r]};
        pk[j] = __builtin_bit_cast(uint32_t, b);
      }
      *(v4u*)(prow + (4 * g + r) * 512) = pk;
    }
    if (g == 0) pl_mx[c][w] = lh;
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    if (w == 0 && L < 16) {
      const float4 l4 = *(const float4*)&pl_mx[L][0];
      *(v2f*)(STAT + (row * 16 + L) * 2) = (v2f){mh, (l4.x + l4.y) + (l4.z + l4.w)};
    }
    return;
  }
  if (g == 0) pl_mx[c][w] = lh;
  __syncthreads();
  {
    const float4 l4 = *(const float4*)&pl_mx[c][0];
    lh = (l4.x + l4.y) + (l4.z + l4.w);
  }
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int head = 4 * g + r;
    const float mr = __shfl(mh, head);
    float l = __shfl(lh, head);
    float factor = 1.f;
    if (HAS_SINK) {
      const float sk = SINK[head] * 1.4426950408889634f;
      const float mf = fmaxf(mr, sk);
      const float sf = (mf == -INFINITY) ? 0.f : mf;
      factor = (mr == -INFINITY) ? 0.f : exp2f(mr - sf);
      l = l * factor + exp2f(sk - sf);
    }
    const float inv = l > 0.f ? factor / l : 0.f;
#pragma unroll
    for (int f = 0; f < 8; ++f)
      stg_[head * 520 + 128 * w + 16 * f + c] = __builtin_bit_cast(uint16_t, (__bf16)(acc[f][r] * inv));
  }
  __syncthreads();
  {
    const int hr = T >> 4, cq = (T & 15) * 32;
    const v4u* sv = (const v4u*)(stg_ + hr * 520 + cq);
    v4u* dv = (v4u*)(OUT + token * out_t + (long)hr * oh + cq);
#pragma unroll
    for (int k = 0; k < 4; ++k)
      dv[k] = sv[k];
  }
}

// Decode kernel (target decode and NextN draft decode, which pass a flat index stream + indptr):
// one query per block, the query's key blocks split over `nsplit` blocks (merged by glm53_mx_merge).
// Separate from the prefill kernels: every split trims its range to its last valid 64-key block,
// and there is no unsplit row scan (prefill-only).
template <bool HAS_SINK, int NP, bool SPLIT, bool AFF = false>
__global__ __launch_bounds__(256, 2) void glm53_mx_decode_split(
    const uint16_t* __restrict__ Q,
    const uint16_t* __restrict__ QR,
    const uint8_t* __restrict__ PAY,
    const uint8_t* __restrict__ SC,
    const uint16_t* __restrict__ ROPE,
    const int* __restrict__ IDX,
    const float* __restrict__ SINK,
    uint16_t* __restrict__ OUT,
    long qt,
    long qh,
    long rt,
    long rh,
    long ps,
    long ss,
    long rs,
    long it,
    long out_t,
    long oh,
    int capacity,
    int topk_all,
    float sm2,
    int nsplit,
    uint16_t* __restrict__ PART,
    float* __restrict__ STAT,
    int ntok) {
  int split, token;
  {
    if (AFF) {  // XCD-affine: every split of query t on XCD t % 8 (workgroup i runs on XCD i % 8)
      const int x_ = blockIdx.x & 7, k_ = blockIdx.x >> 3, r_ = k_ / nsplit;
      split = k_ - r_ * nsplit;
      token = r_ * 8 + x_;
      if (token >= ntok) return;
    } else {
      split = blockIdx.y;
      token = blockIdx.x;
    }
  }
  const int T = threadIdx.x, w = T >> 6, L = T & 63, g = L >> 4, c = L & 15;
  const int nbk = topk_all >> 6;
  const int kb0 = (split * nbk) / nsplit, kb1 = ((split + 1) * nbk) / nsplit;
  // Split (decode / verify) launches trim their range to the last valid 64-block below (rows with
  // short contexts carry a padded tail, so whole splits can be padding). The scan loads are issued
  // with the first K/V block and reduced across the Q quantization, off the critical path.
  int topk = (kb1 - kb0) << 6;
  __shared__ int s_lvw[4];
  __shared__ __attribute__((aligned(16))) uint8_t q8[2][16][528];
  __shared__ __attribute__((aligned(16))) uint8_t qsc[2][16][16];
  __shared__ __attribute__((aligned(16))) uint8_t kv[2][64][256];
  __shared__ __attribute__((aligned(16))) uint8_t ro[2][64][128];
  __shared__ __attribute__((aligned(16))) float sct[2][16][64];
  __shared__ __attribute__((aligned(16))) float sS[16][68];
  __shared__ __attribute__((aligned(4))) uint8_t kokb[2][64][4];
  v4u qv[4];
  {
    const int hh = T >> 4, fb = T & 15;
    const uint16_t* src = Q + token * qt + (long)hh * qh + fb * 32;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      qv[j] = *(const v4u*)(src + 8 * j);
  }
  U8BF qra[2];
#pragma unroll
  for (int m = 0; m < 2; ++m)
    qra[m].q = *(const uint4*)(QR + token * rt + (long)c * rh + 32 * m + 8 * g);

  const int* irow = IDX + (long)token * it + (long)kb0 * 64;
  const uint8_t* ROPEB = (const uint8_t*)ROPE;
  int ip[4], ir[2], isc = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    ip[i] = irow[(4 * w + i) * 4 + (L >> 4)];
#pragma unroll
  for (int i = 0; i < 2; ++i)
    ir[i] = irow[(2 * w + i) * 8 + (L >> 3)];
  isc = irow[L];

  float mh = -INFINITY, lh = 0.f;
  v4f acc[8];
#pragma unroll
  for (int f = 0; f < 8; ++f)
    acc[f] = (v4f){0.f, 0.f, 0.f, 0.f};
  uint32_t psc = 0u;
  int pok = 0;
  int lvS = -1;
  const bool trimS = !(irow[topk - 1] >= 0 && irow[topk - 1] < capacity);
  if (trimS) {
    for (int j = T; j < topk; j += 256) {
      const int v = irow[j];
      if (v >= 0 && v < capacity) lvS = j;
    }
  }

#define GLM53_ISSUED(buf_, kbn_)                                                                       \
  do {                                                                                                 \
    {                                                                                                  \
      const bool ok0 = isc >= 0 && isc < capacity;                                                     \
      psc = *(const uint32_t*)(SC + (uint32_t)((uint32_t)(ok0 ? isc : 0) * (uint32_t)ss + 4 * w));     \
      pok = ok0;                                                                                       \
    }                                                                                                  \
    _Pragma("unroll") for (int i = 0; i < 4; ++i) {                                                    \
      const int key = (4 * w + i) * 4 + (L >> 4);                                                      \
      const int slot = (ip[i] >= 0 && ip[i] < capacity) ? ip[i] : 0;                                   \
      const int lc = (L & 15) ^ (key & 15);                                                            \
      __builtin_amdgcn_global_load_lds(                                                                \
          const_cast<uint8_t*>(PAY + (uint32_t)((uint32_t)slot * (uint32_t)ps + lc * 16)),             \
          AS3(&kv[buf_][(4 * w + i) * 4][0]),                                                          \
          16,                                                                                          \
          0,                                                                                           \
          0);                                                                                          \
    }                                                                                                  \
    _Pragma("unroll") for (int i = 0; i < 2; ++i) {                                                    \
      const int key = (2 * w + i) * 8 + (L >> 3);                                                      \
      const int slot = (ir[i] >= 0 && ir[i] < capacity) ? ir[i] : 0;                                   \
      const int lc = (L & 7) ^ (key & 7);                                                              \
      __builtin_amdgcn_global_load_lds(                                                                \
          const_cast<uint8_t*>(ROPEB + (uint32_t)((uint32_t)slot * (uint32_t)(rs * 2) + lc * 16)),     \
          AS3(&ro[buf_][(2 * w + i) * 8][0]),                                                          \
          16,                                                                                          \
          0,                                                                                           \
          0);                                                                                          \
    }                                                                                                  \
    if ((kbn_) < topk) {                                                                               \
      _Pragma("unroll") for (int i = 0; i < 4; ++i) ip[i] = irow[(kbn_) + (4 * w + i) * 4 + (L >> 4)]; \
      _Pragma("unroll") for (int i = 0; i < 2; ++i) ir[i] = irow[(kbn_) + (2 * w + i) * 8 + (L >> 3)]; \
      isc = irow[(kbn_) + L];                                                                          \
    }                                                                                                  \
  } while (0)

#define GLM53_STORE_SCD(buf_)                                                                     \
  do { /* wave w decodes scale blocks 4w..4w+3 of key L */                                        \
    bool ok = pok;                                                                                \
    _Pragma("unroll") for (int b = 0; b < 4; ++b) ok = ok && (((psc >> (8 * b)) & 255u) != 255u); \
    kokb[buf_][L][w] = (uint8_t)ok;                                                               \
    _Pragma("unroll") for (int b = 0; b < 4; ++b) {                                               \
      const uint32_t e_ = (psc >> (8 * b)) & 255u;                                                \
      sct[buf_][4 * w + b][L] = ok ? __uint_as_float(e_ == 0u ? 0x00400000u : (e_ << 23)) : 1.0f; \
    }                                                                                             \
  } while (0)

  GLM53_ISSUED(0, 64);
  {  // Q -> two e4m3 terms, one 32-wide block per thread
    const int hh = T >> 4, fb = T & 15;
    float x[32];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v4u v = qv[j];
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
        *(int*)&q8[term][hh][fb * 32 + j] = pk;
        x[j] -= __builtin_amdgcn_cvt_f32_fp8(pk, 0) * scl;
        x[j + 1] -= __builtin_amdgcn_cvt_f32_fp8(pk, 1) * scl;
        x[j + 2] -= __builtin_amdgcn_cvt_f32_fp8(pk, 2) * scl;
        x[j + 3] -= __builtin_amdgcn_cvt_f32_fp8(pk, 3) * scl;
      }
      qsc[term][hh][fb] = (uint8_t)code;
    }
  }
  GLM53_STORE_SCD(0);
  if (trimS) {
    lvS = max(lvS, __shfl_xor(lvS, 32));
    lvS = max(lvS, __shfl_xor(lvS, 16));
    lvS = max(lvS, __shfl_xor(lvS, 8));
    lvS = max(lvS, __shfl_xor(lvS, 4));
    lvS = max(lvS, __shfl_xor(lvS, 2));
    lvS = max(lvS, __shfl_xor(lvS, 1));
    if (L == 0) s_lvw[w] = lvS;
  }
  __syncthreads();
  if (trimS) {
    // Empty splits (all padding) run zero iterations and publish m = -inf, l = 0; the merge skips them.
    const int lmax = max(max(s_lvw[0], s_lvw[1]), max(s_lvw[2], s_lvw[3]));
    topk = lmax < 0 ? 0 : ((lmax + 64) >> 6) << 6;
  }
  v8i qa[2][4];
  int qs[2][4];
#pragma unroll
  for (int term = 0; term < 2; ++term)
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const v4u a0 = *(const v4u*)&q8[term][c][t * 128 + 16 * g];
      const v4u a1 = *(const v4u*)&q8[term][c][t * 128 + 64 + 16 * g];
      qa[term][t] = (v8i){(int)a0.x, (int)a0.y, (int)a0.z, (int)a0.w, (int)a1.x, (int)a1.y, (int)a1.z, (int)a1.w};
      qs[term][t] = qsc[term][c][t * 4 + g];
    }
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  __syncthreads();
  const int k2 = c >> 1, which = c & 1;
  int buf = 0;
#pragma unroll 1
  for (int kb = 0; kb < topk; kb += 64) {
    const bool more = kb + 64 < topk;
    if (more) GLM53_ISSUED(buf ^ 1, kb + 128);
    {  // QK for keys 16w + c
      const int n = 16 * w + c;
      v4f s = {0.f, 0.f, 0.f, 0.f};
      v4u kwa[4], rba[2];
#pragma unroll
      for (int t = 0; t < 4; ++t)
        kwa[t] = ds128(ldsaddr(&kv[buf][n][((4 * t + g) ^ (n & 15)) * 16]));
#pragma unroll
      for (int m = 0; m < 2; ++m)
        rba[m] = ds128(ldsaddr(&ro[buf][n][((4 * m + g) ^ (n & 7)) * 16]));
      asm volatile("s_waitcnt lgkmcnt(0)"
                   : "+v"(kwa[0]), "+v"(kwa[1]), "+v"(kwa[2]), "+v"(kwa[3]), "+v"(rba[0]), "+v"(rba[1])::"memory");
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const v4u kw = kwa[t];
        v8i b = {(int)kw.x, (int)kw.y, (int)kw.z, (int)kw.w, 0, 0, 0, 0};
        const int sb = (int)(__float_as_uint(sct[buf][t * 4 + g][n]) >> 23);
#pragma unroll
        for (int term = 0; term < 2; ++term) {
          s = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(qa[term][t], b, s, 0, 4, 0, qs[term][t], 0, sb);
        }
      }
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        U8BF rb;
        rb.q = make_uint4(rba[m].x, rba[m].y, rba[m].z, rba[m].w);
        s = __builtin_amdgcn_mfma_f32_16x16x32_bf16(qra[m].v, rb.v, s, 0, 0, 0);
      }
      const bool okk = *(const uint32_t*)&kokb[buf][n][0] == 0x01010101u;
#pragma unroll
      for (int r = 0; r < 4; ++r)
        sS[4 * g + r][n] = okk ? s[r] * sm2 : -INFINITY;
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
    // Row max: lanes 16 apart hold the same head. Reduce across them only when some lane of the wave
    // exceeds the running reference by more than 2^8 (always on the first block); otherwise every lane
    // keeps the row-uniform reference mh, which is what the lazy rescale needs.
    const bool need = __builtin_amdgcn_ballot_w64(mx > mh + 8.f) != 0ull;
    if (need) mx = xmax32(xmax16(mx));
    const bool grow = need && mx > mh + 8.f;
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
    lh = lh * al + sm;  // per-lane partial row sum (same reference across the row); reduced after the loop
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
      U8H pa[NP];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const v2h hv = {(_Float16)p[kk][2 * j], (_Float16)p[kk][2 * j + 1]};
        pa[0].u[j] = __builtin_bit_cast(uint32_t, hv);
        if (NP > 1) {
          const v2h lv = {(_Float16)(p[kk][2 * j] - (float)hv[0]), (_Float16)(p[kk][2 * j + 1] - (float)hv[1])};
          pa[NP - 1].u[j] = __builtin_bit_cast(uint32_t, lv);
        }
      }
      const int key = 32 * kk + 8 * g + k2;
      v2i tra[4];
#pragma unroll
      for (int q = 0; q < 4; ++q)
        tra[q] = dstr4(ldsaddr(&kv[buf][key][((4 * w + q) ^ (key & 15)) * 16 + which * 8]));
      asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(tra[0]), "+v"(tra[1]), "+v"(tra[2]), "+v"(tra[3])::"memory");
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int fp = 4 * w + q;
        const v2i t = tra[q];
        const float4 s_lo = *(const float4*)&sct[buf][fp][32 * kk + 8 * g];
        const float4 s_hi = *(const float4*)&sct[buf][fp][32 * kk + 8 * g + 4];
        const float sfa[8] = {s_lo.x, s_lo.y, s_lo.z, s_lo.w, s_hi.x, s_hi.y, s_hi.z, s_hi.w};
        uint32_t pb[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const float sf = sfa[k];
          const uint32_t word = (k < 4) ? (uint32_t)t.x : (uint32_t)t.y;
          v2h prr;
          if ((k & 3) == 0)
            prr = __builtin_amdgcn_cvt_scalef32_pk_f16_fp4(word, sf, 0);
          else if ((k & 3) == 1)
            prr = __builtin_amdgcn_cvt_scalef32_pk_f16_fp4(word, sf, 1);
          else if ((k & 3) == 2)
            prr = __builtin_amdgcn_cvt_scalef32_pk_f16_fp4(word, sf, 2);
          else
            prr = __builtin_amdgcn_cvt_scalef32_pk_f16_fp4(word, sf, 3);
          pb[k] = __builtin_bit_cast(uint32_t, prr);
        }
        U8H b0, b1;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          // b0 takes the low halves (feature 0), b1 the high halves (feature 1) of keys 2k, 2k+1: one v_perm each.
          b0.u[k] = __builtin_amdgcn_perm(pb[2 * k + 1], pb[2 * k], 0x05040100u);
          b1.u[k] = __builtin_amdgcn_perm(pb[2 * k + 1], pb[2 * k], 0x07060302u);
        }
#pragma unroll
        for (int tt = 0; tt < NP; ++tt) {
          acc[2 * q] = __builtin_amdgcn_mfma_f32_16x16x32_f16(pa[tt].v, b0.v, acc[2 * q], 0, 0, 0);
          acc[2 * q + 1] = __builtin_amdgcn_mfma_f32_16x16x32_f16(pa[tt].v, b1.v, acc[2 * q + 1], 0, 0, 0);
        }
      }
    }
    if (more) GLM53_STORE_SCD(buf ^ 1);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    buf ^= 1;
  }
  lh = xsum32(xsum16(lh));
  if (SPLIT) {
    // Lane-order unnormalized BF16 partial (layout: see glm53_mx_merge), straight from the accumulators.
    const long row = (long)token * nsplit + split;
    uint16_t* const prow = PART + row * (16 * 512) + (w * 16 + c) * 8;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      v4u pk;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const v2bf b = {(__bf16)acc[2 * j][r], (__bf16)acc[2 * j + 1][r]};
        pk[j] = __builtin_bit_cast(uint32_t, b);
      }
      *(v4u*)(prow + (4 * g + r) * 512) = pk;
    }
    if (w == 0 && L < 16) *(v2f*)(STAT + (row * 16 + L) * 2) = (v2f){mh, lh};
    return;
  }
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int head = 4 * g + r;
    const float mr = __shfl(mh, head);
    float l = __shfl(lh, head);
    float factor = 1.f;
    if (HAS_SINK) {
      const float sk = SINK[head] * 1.4426950408889634f;
      const float mf = fmaxf(mr, sk);
      const float sf = (mf == -INFINITY) ? 0.f : mf;
      factor = (mr == -INFINITY) ? 0.f : exp2f(mr - sf);
      l = l * factor + exp2f(sk - sf);
    }
    const float inv = l > 0.f ? factor / l : 0.f;
#pragma unroll
    for (int f = 0; f < 8; ++f)
      ((uint16_t*)&kv[0][0][0])[head * 520 + 128 * w + 16 * f + c] =
          __builtin_bit_cast(uint16_t, (__bf16)(acc[f][r] * inv));
  }
  __syncthreads();
  {
    const int hr = T >> 4, cq = (T & 15) * 32;
    const v4u* sv = (const v4u*)((uint16_t*)&kv[0][0][0] + hr * 520 + cq);
    v4u* dv = (v4u*)(OUT + token * out_t + (long)hr * oh + cq);
#pragma unroll
    for (int k = 0; k < 4; ++k)
      dv[k] = sv[k];
  }
}

// Wave-uniform 32-bit constant in an SGPR (s_mov_b32): VOP3 forms cannot encode literals on gfx950, and
// without this the compiler parks such literals in VGPRs for the whole key loop.
__device__ __forceinline__ uint32_t sgpr_const(uint32_t v) {
  uint32_t r;
  asm("s_mov_b32 %0, %1" : "=s"(r) : "s"(v));
  return r;
}

// ds_read_b128 with a compile-time byte offset (the 16-bit DS offset field).
template <int OFF>
__device__ __forceinline__ uint32_t ds32o(uint32_t a) {
  static_assert(OFF >= 0 && OFF < 65536, "DS offset");
  uint32_t r;
  asm volatile("ds_read_b32 %0, %1 offset:%2" : "=v"(r) : "v"(a), "n"(OFF));
  return r;
}
template <int OFF>
__device__ __forceinline__ uint32_t dsu8o(uint32_t a) {
  static_assert(OFF >= 0 && OFF < 65536, "DS offset");
  uint32_t r;
  asm volatile("ds_read_u8 %0, %1 offset:%2" : "=v"(r) : "v"(a), "n"(OFF));
  return r;
}
template <int OFF>
__device__ __forceinline__ v4u ds128o(uint32_t a) {
  static_assert(OFF >= 0 && OFF < 65536, "DS offset");
  v4u r;
  asm volatile("ds_read_b128 %0, %1 offset:%2" : "=v"(r) : "v"(a), "n"(OFF));
  return r;
}

// prefill_long gather loads the compiler does not track (scale word, RoPE, index loads). Their waits are
// explicit s_waitcnt vmcnt(N) statements that name the destination registers ("+v"), so the compiler can
// neither insert conservative waits of its own nor copy an in-flight register.
template <int OFF>
__device__ __forceinline__ v4u gld128(const void* base, uint32_t off) {
  v4u r;
  asm volatile("global_load_dwordx4 %0, %1, %2 offset:%3" : "=v"(r) : "v"(off), "s"(base), "n"(OFF) : "memory");
  return r;
}
template <int OFF>
__device__ __forceinline__ uint32_t gld32(const void* base, uint32_t off) {
  uint32_t r;
  asm volatile("global_load_dword %0, %1, %2 offset:%3" : "=v"(r) : "v"(off), "s"(base), "n"(OFF) : "memory");
  return r;
}

// prefill_long helper: store 4 FP16 probabilities (keys 4g..4g+3 of one head) into the P tile(s).
template <int NP>
__device__ __forceinline__ void pl_put_p(_Float16* dst, const float (&p)[4]) {
  const v2h h0 = {(_Float16)p[0], (_Float16)p[1]}, h1 = {(_Float16)p[2], (_Float16)p[3]};
  *(uint2*)dst = make_uint2(__builtin_bit_cast(uint32_t, h0), __builtin_bit_cast(uint32_t, h1));
  if (NP > 1) {
    const v2h l0 = {(_Float16)(p[0] - (float)h0[0]), (_Float16)(p[1] - (float)h0[1])};
    const v2h l1 = {(_Float16)(p[2] - (float)h1[0]), (_Float16)(p[3] - (float)h1[1])};
    *(uint2*)(dst + 16 * 72) = make_uint2(__builtin_bit_cast(uint32_t, l0), __builtin_bit_cast(uint32_t, l1));
  }
}

template <bool HAS_SINK, int NP, bool SPLIT, bool AFF = false>
// Unsplit prefill (thousands of query rows, one block each): single K/V buffer, Q fragments read
// from LDS each block (one kept in registers) and RoPE in registers -> <= 128 VGPR, 40.7 KB LDS, 4 blocks/CU.
// Latency of the next gather is hidden by the other resident blocks instead of a second buffer.
// QK computes S^T (K = A operand, Q = B operand), so each wave exponentiates only its own 16 keys.
__global__ __launch_bounds__(256, 4) void glm53_mx_prefill_long(
    const uint16_t* __restrict__ Q,
    const uint16_t* __restrict__ QR,
    const uint8_t* __restrict__ PAY,
    const uint8_t* __restrict__ SC,
    const uint16_t* __restrict__ ROPE,
    const int* __restrict__ IDX,
    const float* __restrict__ SINK,
    uint16_t* __restrict__ OUT,
    long qt,
    long qh,
    long rt,
    long rh,
    long ps,
    long ss,
    long rs,
    long it,
    long out_t,
    long oh,
    int capacity,
    int topk_all,
    float sm2,
    int nsplit,
    uint16_t* __restrict__ PART,
    float* __restrict__ STAT,
    int ntok) {
  int split, token;
  {
    if (AFF) {  // XCD-affine: every split of query t on XCD t % 8 (workgroup i runs on XCD i % 8)
      const int x_ = blockIdx.x & 7, k_ = blockIdx.x >> 3, r_ = k_ / nsplit;
      split = k_ - r_ * nsplit;
      token = r_ * 8 + x_;
      if (token >= ntok) return;
    } else {
      split = blockIdx.y;
      token = blockIdx.x;
    }
  }
  const int T = threadIdx.x, w = T >> 6, L = T & 63, g = L >> 4, c = L & 15;
  int nbk = topk_all >> 6;
  const int last_ = IDX[(long)token * it + topk_all - 1];
  if (nsplit == 1 && !(last_ >= 0 && last_ < capacity)) {
    // Unsplit prefill (thousands of query rows, one block each): key blocks after the last valid
    // index hold only padding (-1 / out of range) and contribute nothing. Short contexts
    // (kv < topk) leave most of the 2048-wide row padded, so stop at the last valid block. The
    // row scan is one coalesced 8 KB read whose latency other resident blocks hide; split
    // (decode-shaped) launches keep the full row and skip the scan.
    __shared__ int s_last;
    if (T == 0) s_last = -1;
    __syncthreads();
    const int* row_all = IDX + (long)token * it;
    int lv = -1;
    for (int j = T; j < topk_all; j += 256) {
      const int v = row_all[j];
      if (v >= 0 && v < capacity) lv = j;
    }
    lv = max(lv, __shfl_xor(lv, 32));
    lv = max(lv, __shfl_xor(lv, 16));
    lv = max(lv, __shfl_xor(lv, 8));
    lv = max(lv, __shfl_xor(lv, 4));
    lv = max(lv, __shfl_xor(lv, 2));
    lv = max(lv, __shfl_xor(lv, 1));
    if (L == 0 && lv >= 0) atomicMax(&s_last, lv);
    __syncthreads();
    nbk = max((s_last + 64) >> 6, 1);
  }
  const int kb0 = (split * nbk) / nsplit, kb1 = ((split + 1) * nbk) / nsplit;
  // Split (decode / verify) launches trim their range to the last valid 64-block below (rows with
  // short contexts carry a padded tail, so whole splits can be padding). The scan loads are issued
  // with the first K/V block and reduced across the Q quantization, off the critical path.
  int topk = (kb1 - kb0) << 6;
  __shared__ int s_lvw[4];
  // LDS diet (about 40.7 KB; VGPRs keep 4 blocks/CU). q8 is dead after the last QK, so the epilogue stages
  // 16 heads there at the bank-conflict-free pitch of 520 BF16 (16 * 520 * 2 = 16640 B <= sizeof q8).
  // scr / kokb are single buffers: they are rewritten only after the post-PV barrier, once every read of
  // the current block is done. qsc is live only in the prologue (read into registers before the loop), so
  // it aliases the P tile.
  // q8: Q e4m3 terms in MFMA fragment order: q8[term][2t + h][16 * (16 g + c) + b] holds byte b of
  // head c, features 128 t + 64 h + 16 g + b (the B-operand half h of chunk t for lane 16 g + c). A wave's
  // b128 fragment read is 1 KB contiguous (conflict-free, no padding, one address VGPR).
  __shared__ __attribute__((aligned(16))) uint8_t q8[2][8][1024];
  __shared__ __attribute__((aligned(16))) uint8_t kv[1][64][256];
  // Scale tiles: scr = raw UE8M0 bytes of the block in kv (QK exponents, PV prep input), kokb = per-key
  // valid flags, sct = PV decode words (rows 4w..4w+3 private to wave w).
  __shared__ __attribute__((aligned(16))) uint32_t sct[16][64];       // [fb][key]: S / R pair words, see GLM53_PREP_SR
  __shared__ __attribute__((aligned(16))) uint8_t scr[64][16];        // [key][fb]
  __shared__ __attribute__((aligned(16))) _Float16 pl_p[NP][16][72];  // P tile [head][key], FP16
  __shared__ __attribute__((aligned(16))) float pl_mx[16][4];         // per-head per-wave max / row sum
  __shared__ __attribute__((aligned(4))) uint8_t pl_need[4];          // per-wave "reference must grow" flag
  __shared__
      __attribute__((aligned(16))) uint8_t kokb[64][4];  // [key][j]: blocks 4j..4j+3 valid; read as 16 B (4 keys)
  uint8_t (&qsc)[2][16][16] = *reinterpret_cast<uint8_t (*)[2][16][16]>(&pl_p[0][0][0]);
  uint16_t* const stg_ = (uint16_t*)&q8[0][0][0];
  v4u qv[4];
  {
    const int hh = T & 15, fb = T >> 4;
    const uint16_t* src = Q + token * qt + (long)hh * qh + fb * 32;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      qv[j] = *(const v4u*)(src + 8 * j);
  }
  U8BF qra[2];
#pragma unroll
  for (int m = 0; m < 2; ++m)
    qra[m].q = *(const uint4*)(QR + token * rt + (long)c * rh + 32 * m + 8 * g);

  const int* irow = IDX + (long)token * it + (long)kb0 * 64;
  const uint8_t* ROPEB = (const uint8_t*)ROPE;
  int ip[4], irn, isc = 0;
  v4u rpf[2];  // RoPE chunks g and 4+g of key 16w+c, straight to registers (QK reads them in place)
#pragma unroll
  for (int i = 0; i < 4; ++i)
    ip[i] = irow[(4 * w + i) * 4 + (L >> 4)];
  irn = irow[16 * w + c];
  isc = irow[16 * w + (L >> 2)];

  float mh = -INFINITY, lh = 0.f;
  v4f acc[8];
#pragma unroll
  for (int f = 0; f < 8; ++f)
    acc[f] = (v4f){0.f, 0.f, 0.f, 0.f};
  uint32_t psc = 0u;
  int pok = 0;
  int lvS = -1;
  const bool trimS = nsplit > 1 && !(irow[topk - 1] >= 0 && irow[topk - 1] < capacity);
  if (trimS) {
    for (int j = T; j < topk; j += 256) {
      const int v = irow[j];
      if (v >= 0 && v < capacity) lvS = j;
    }
  }

  // Bookkeeping invariants of the gather (hoisted out of the key loop). An index is valid iff
  // (uint32_t)idx < capacity (one unsigned compare). Invalid entries are clamped with one v_min_u32 to
  // the last slot instead of slot 0: the loaded payload / RoPE / scale bytes of such a key are never
  // used (its score is masked to -inf through kokb and its STORE_SCL exponents are sanitized), and the
  // last slot is in bounds like slot 0. Slot offsets use 24-bit multiplies: slot * ps already has to
  // fit in the 32-bit offset (ps >= 256), so slot < 2^24 holds wherever the 32-bit product is exact.
  const uint32_t capu = (uint32_t)capacity;
  const uint32_t capm1 = __builtin_amdgcn_readfirstlane(capu > 0u ? capu - 1u : 0u);
  // SGPR constants of the key loop (see sgpr_const)
  const uint32_t kSR1_ = sgpr_const(0x3C003C00u), kE127_ = sgpr_const(127u), kE140_ = sgpr_const(140u),
                 kR15_ = sgpr_const(15u << 10);
  const float kNinf_ = __uint_as_float(sgpr_const(0xFF800000u));
  const int wu = __builtin_amdgcn_readfirstlane(w);  // wave-uniform copy of w (SGPR LDS addresses)
  const uint32_t ps_u = (uint32_t)ps, ss_u = (uint32_t)ss, rs2_u = (uint32_t)(rs * 2);
  uint32_t lcoff[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    lcoff[i] = (uint32_t)((c ^ (4 * i + g)) * 16);  // swizzled 16 B chunk of key (4w + i) * 4 + g
  // Scale gather: one 4 B load per lane covering each key once per CTA (key 16w + (L >> 2), blocks
  // 4 (L & 3) .. +3), instead of every wave loading 4 B of all 64 keys (4x the L1/L2 requests).
  const uint32_t scoff = (uint32_t)(4 * (L & 3)), rpoff = (uint32_t)(g * 16);
  const int ipo = 16 * w + g, irno = 16 * w + c, isco = 16 * w + (L >> 2);
#define GLM53_IDXLOAD(kbn_)                                                  \
  do {                                                                       \
    const int* inx_ = irow + (kbn_);                                         \
    _Pragma("unroll") for (int i = 0; i < 4; ++i) ip[i] = inx_[ipo + 4 * i]; \
    irn = inx_[irno];                                                        \
    isc = inx_[isco];                                                        \
  } while (0)

#define GLM53_ISSUEL(buf_, kbn_)                                                              \
  do {                                                                                        \
    {                                                                                         \
      pok = (uint32_t)isc < capu;                                                             \
      psc = *(const uint32_t*)(SC + umad24(umin32((uint32_t)isc, capm1), ss_u, scoff));       \
    }                                                                                         \
    _Pragma("unroll") for (int i = 0; i < 4; ++i) {                                           \
      __builtin_amdgcn_global_load_lds(                                                       \
          const_cast<uint8_t*>(PAY + umad24(umin32((uint32_t)ip[i], capm1), ps_u, lcoff[i])), \
          AS3(&kv[buf_][(4 * wu + i) * 4][0]),                                                \
          16,                                                                                 \
          0,                                                                                  \
          0);                                                                                 \
    }                                                                                         \
    {                                                                                         \
      const uint8_t* rp_ = ROPEB + umad24(umin32((uint32_t)irn, capm1), rs2_u, rpoff);        \
      rpf[0] = *(const v4u*)(rp_);                                                            \
      rpf[1] = *(const v4u*)(rp_ + 64);                                                       \
    }                                                                                         \
    if ((kbn_) < topk) GLM53_IDXLOAD(kbn_);                                                   \
  } while (0)

  // End of an iteration (critical path: right after the gather wait, before the barrier) only stores
  // the raw scale bytes and the valid flags: lane L of wave w owns key 16w + (L >> 2), blocks
  // 4 (L & 3) .. +3. kokb[key][L & 3] = 1 iff the key index is valid and those four UE8M0 bytes are
  // not NaN (0xFF); the QK requires all four flags (same rule as before: index valid, no NaN block).
#define GLM53_STORE_SCL()                                                                               \
  do {                                                                                                  \
    const uint32_t ffm_ = (0xFEFEFEFEu - psc) & psc & 0x80808080u; /* != 0 iff a byte is 0xFF */        \
    (&kokb[0][0])[T] = (uint8_t)(pok && ffm_ == 0u);               /* kokb[16w + (L >> 2)][L & 3] */    \
    ((uint32_t*)&scr[0][0])[T] = psc;                              /* scr[16w + (L >> 2)][4 (L & 3)] */ \
  } while (0)

  // PV decode words, built wave-locally right after the QK (the LDS reads are issued with the QK
  // fragment reads and the VALU fills the QK MFMA chain; no barrier is needed because rows 4w..4w+3
  // of sct are read only by wave w's PV). Per key pair (2j, 2j+1) and 32-feature block fb, two dwords
  // (keys in groups of 8 = 4 pairs: [S0 S1 S2 S3 R0 R1 R2 R3], one ds_read_b128 each):
  //   S = m << 23
  //   R = f16(2^(e_even - m)) | f16(2^(e_odd - m)) << 16
  // with e_even / e_odd the pair's (sanitized) exponents and m = max(min(e_even, e_odd), 104).
  // v_cvt_scalef32_pk_f16_fp4 reads only the exponent field of its fp32 scale (sign and mantissa are
  // ignored), so S is directly the common decode scale 2^(m - 127) of the pair. Invalid keys mirror
  // their partner's exponents (both invalid: 127), so they never widen a pair.
  // Fast PV path condition (per wave and block, ballot): every pair has e - m in [0, 7] for both keys,
  // i.e. min exponent >= 104 and spread <= 7. Then decoding both keys at 2^(m - 127) is exact (a decoded
  // E2M1 value stays >= 2^-24, the FP16 subnormal step, and below 6 * 2^(e - 127) of the larger key), and
  // P' = f16(P) * 2^(e - m) is exact in FP16 for P < 512 (P <= 2^8 under the lazy softmax reference):
  // each product P' * V' equals the permuted path's f16(P) * f16(v * 2^(e - 127)) bit for bit.
  // Otherwise the wave takes the exact two-pass fallback for that block (GLM53_FALLBACK_ROWS).
  const uint32_t selE0 = (L & 1) ? 0x0C020C06u : 0x0C040C00u;  // even lane: blocks 0,1; odd lane: 2,3
  // Word of pair j = L >> 1 in its 8-key group: S at dword 8 (j >> 2) + (j & 3), R four dwords later.
  const uint32_t scwo = (uint32_t)(((4 * w + 2 * (L & 1)) * 64 + (L & ~7) + ((L >> 1) & 3)) * 4);
#define GLM53_PREP_SR(raw_, okd_, badm_)                                                                   \
  do { /* wave w: blocks 4w..4w+3 of key L (raw_) -> pair words of pair L >> 1 */                          \
    const bool ok = (okd_) == 0x01010101u;                                                                 \
    const uint32_t x_ = ok ? (raw_) : 0x7F7F7F7Fu;                                                         \
    const uint32_t xp_ = (uint32_t)__builtin_amdgcn_mov_dpp((int)x_, 0xB1, 0xF, 0xF, false);               \
    const uint32_t y_ = ok ? x_ : xp_;                                                                     \
    const uint32_t yp_ = (uint32_t)__builtin_amdgcn_mov_dpp((int)y_, 0xB1, 0xF, 0xF, false);               \
    uint32_t bad_ = 0u;                                                                                    \
    uint2 sr_[2];                                                                                          \
    _Pragma("unroll") for (int b = 0; b < 2; ++b) {                                                        \
      const v2u16 E_ = __builtin_bit_cast(v2u16, __builtin_amdgcn_perm(yp_, y_, selE0 + 0x10001u * b));    \
      const v2u16 M_ = __builtin_elementwise_max(__builtin_elementwise_min(E_, E_.yx), (v2u16){104, 104}); \
      const uint32_t D_ = __builtin_bit_cast(uint32_t, (v2u16)(E_ - M_));                                  \
      bad_ |= D_;                                                                                          \
      sr_[b].y = (D_ << 10) + kSR1_;                                                                       \
      sr_[b].x = __builtin_bit_cast(uint32_t, M_) << 23;                                                   \
    }                                                                                                      \
    badm_ = __builtin_amdgcn_ballot_w64((bad_ & 0xFFF8FFF8u) != 0u);                                       \
    uint32_t* sw_ = (uint32_t*)((uint8_t*)&sct[0][0] + scwo);                                              \
    sw_[0] = sr_[0].x;                                                                                     \
    sw_[4] = sr_[0].y;                                                                                     \
    sw_[64] = sr_[1].x;                                                                                    \
    sw_[68] = sr_[1].y;                                                                                    \
  } while (0)

  // Fallback (rare, wave-uniform): two passes of the same fast PV code. The wave rewrites its own tile
  // rows (blocks 4w..4w+3 are read only by this wave's PV; the QK reads of the exponent bytes are
  // unaffected) so that pass 0 decodes every pair at the even key's exponent with R = (2^r, 0) and
  // pass 1 at the odd key's with R = (0, 2^r). The decode exponent is clamped to 140 (|v| * 2^13 <=
  // 49152, finite) and the excess r = min(e - 140, 7) moves to P: the masked key of a pair decodes
  // finite and contributes 0 * finite = 0, and every active product equals the per-key product
  // f16(P) * f16(v * 2^(e - 127)) for all e <= 147 (and stays finite above).
#define GLM53_FALLBACK_ROWS(pass_)                                                                           \
  do {                                                                                                       \
    int Tf_ = T;                                                                                             \
    asm volatile("" : "+v"(Tf_));                                                                            \
    const int Lf_ = Tf_ & 63, wf_ = Tf_ >> 6;                                                                \
    const uint32_t scwf_ = (uint32_t)(((4 * wf_ + 2 * (Lf_ & 1)) * 64 + (Lf_ & ~7) + ((Lf_ >> 1) & 3)) * 4); \
    uint32_t* fw_ = (uint32_t*)((uint8_t*)&sct[0][0] + scwf_);                                               \
    _Pragma("unroll") for (int b = 0; b < 2; ++b) {                                                          \
      /* key (L & ~1) + pass of this lane's pair, block 4w + 2 (L & 1) + b; invalid keys -> 127 */           \
      const int fk_ = (Lf_ & ~1) + (pass_), fb_ = 4 * wf_ + 2 * (Lf_ & 1) + b;                               \
      const uint32_t fkd_ = *(const uint32_t*)&kokb[fk_][0], fe_ = scr[fk_][fb_];                            \
      const uint32_t e_ = fkd_ == 0x01010101u ? fe_ : kE127_;                                                \
      const uint32_t ec_ = umin32(e_, kE140_), r_ = umin32(e_ - ec_, 7u);                                    \
      fw_[64 * b] = ec_ << 23;                                                                               \
      fw_[64 * b + 4] = ((r_ << 10) + kR15_) << ((pass_) ? 16 : 0);                                          \
    }                                                                                                        \
  } while (0)

  GLM53_ISSUEL(0, 64);
  {  // Q -> two e4m3 terms, one 32-wide block per thread (head T & 15: each 16-lane phase of the b128
     // fragment stores covers 16 consecutive 16 B slots)
    const int hh = T & 15, fb = T >> 4;
    float x[32];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v4u v = qv[j];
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
      v4u pkv[2];
#pragma unroll
      for (int j = 0; j < 32; j += 4) {
        int pk = __builtin_amdgcn_cvt_pk_fp8_f32(x[j] * inv, x[j + 1] * inv, 0, false);
        pk = __builtin_amdgcn_cvt_pk_fp8_f32(x[j + 2] * inv, x[j + 3] * inv, pk, true);
        pkv[j >> 4][(j >> 2) & 3] = (uint32_t)pk;
        x[j] -= __builtin_amdgcn_cvt_f32_fp8(pk, 0) * scl;
        x[j + 1] -= __builtin_amdgcn_cvt_f32_fp8(pk, 1) * scl;
        x[j + 2] -= __builtin_amdgcn_cvt_f32_fp8(pk, 2) * scl;
        x[j + 3] -= __builtin_amdgcn_cvt_f32_fp8(pk, 3) * scl;
      }
      // features 32 fb + 16 s .. +15: fragment fb >> 1, lane group g = 2 (fb & 1) + s
#pragma unroll
      for (int s = 0; s < 2; ++s)
        *(v4u*)&q8[term][fb >> 1][(16 * (2 * (fb & 1) + s) + hh) * 16] = pkv[s];
      qsc[term][hh][fb] = (uint8_t)code;
    }
  }
  GLM53_STORE_SCL();
  if (trimS) {
    lvS = max(lvS, __shfl_xor(lvS, 32));
    lvS = max(lvS, __shfl_xor(lvS, 16));
    lvS = max(lvS, __shfl_xor(lvS, 8));
    lvS = max(lvS, __shfl_xor(lvS, 4));
    lvS = max(lvS, __shfl_xor(lvS, 2));
    lvS = max(lvS, __shfl_xor(lvS, 1));
    if (L == 0) s_lvw[w] = lvS;
  }
  __syncthreads();
  if (trimS) {
    // Empty splits (all padding) run zero iterations and publish m = -inf, l = 0; the merge skips them.
    const int lmax = max(max(s_lvw[0], s_lvw[1]), max(s_lvw[2], s_lvw[3]));
    topk = lmax < 0 ? 0 : ((lmax + 64) >> 6) << 6;
  }
  // topk comes from LDS (row scan), which the compiler cannot prove block-uniform; it is. A uniform
  // trip count keeps the loop control and the per-block PV path flag in SGPRs.
  topk = __builtin_amdgcn_readfirstlane(topk);
  // Q block scales packed one byte per 128-wide chunk t (byte t = block 4t + g); OPSEL_B selects the byte.
  uint32_t qsp[2];
#pragma unroll
  for (int term = 0; term < 2; ++term)
    qsp[term] = (uint32_t)qsc[term][c][g] | ((uint32_t)qsc[term][c][4 + g] << 8) |
                ((uint32_t)qsc[term][c][8 + g] << 16) | ((uint32_t)qsc[term][c][12 + g] << 24);
  // names the prologue's VGPR loads so that the compiler also sees them complete (else it re-waits in the loop)
  asm volatile("s_waitcnt vmcnt(0)"
               : "+v"(rpf[0]),
                 "+v"(rpf[1]),
                 "+v"(psc),
                 "+v"(ip[0]),
                 "+v"(ip[1]),
                 "+v"(ip[2]),
                 "+v"(ip[3]),
                 "+v"(irn),
                 "+v"(isc)::"memory");
  __syncthreads();
  // tr_b4 row of this lane: key 8g + (c & 7) (+ 32 kk), feature half c >> 3; chunk swizzle key & 15.
  const int trkey = 8 * g + (c & 7), trsw = trkey & 15;
  // VGPR budget (4 blocks/CU needs <= 128): the 4 K-row and 4 tr_b4 addresses and the gather offsets are
  // not held across the loop. Each is one VALU per block from a per-block copy of one base (the copy is
  // opaque to the compiler, so it cannot hoist them back into loop-invariant registers). Offsets are
  // relative to kv; chunk swizzles are XORs on bits 4..7, disjoint from the row bits.
  //   K row n = 16w + c, chunk (4t + g) ^ c :  kbr ^ 64 t,   kbr = 256 n + 16 (c ^ g)
  //   tr_b4 row trkey, chunk (4w + q) ^ trsw:  tbr ^ 16 (4w + q),   tbr = 256 trkey + 8 (c >> 3) + 16 trsw
  const uint32_t kbr = (uint32_t)(256 * (16 * w + c) + 16 * (c ^ g));
  const uint32_t tbr = (uint32_t)(256 * trkey + 8 * (c >> 3) + 16 * trsw);
  const uint32_t kv0 = ldsaddr(&kv[0][0][0]);
  const uint32_t q8l = ldsaddr(&q8[0][0][0]) + 16u * (uint32_t)L;  // this lane's Q fragment slot
  float msafe = 0.f;  // (mh == -inf) ? 0 : mh, the row-uniform exp reference
#pragma unroll 1
  for (int kb = 0; kb < topk; kb += 64) {
    uint32_t kbq = kbr, tbq = tbr;
    asm volatile("" : "+v"(kbq), "+v"(tbq));
    // PV prep inputs: raw exponents of key L, blocks 4w..4w+3, and its valid flags.
    // (asm reads: covered by the first wait of the QK pipeline below, not by a compiler lgkmcnt(0))
    uint32_t prraw = ds32o<0>(ldsaddr(&scr[L][4 * w]));
    uint32_t prok = ds32o<0>(ldsaddr(&kokb[L][0]));
    float x[4];
    {  // S^T for keys 16w + 4g + r (rows) x heads c (cols): K is the A operand, Q the B operand
      const int n = 16 * w + c;
      v4f s = {0.f, 0.f, 0.f, 0.f};
      // Software-pipelined chain of the 8 scaled MFMAs (step k: chunk t = k >> 1, Q term k & 1): the Q
      // fragment of step k + 1 and, at odd steps, the K chunk of the next t are read while step k runs.
      // K chunk t: kv[0][n][((4t + g) ^ (n & 15)) * 16]. Q fragment: q8[term][2t + h][16 L] (h = 0, 1).
      // sb[t] = scr[n][4t + g]: exact UE8M0 exponent of key n, block 4t + g (read with K chunk t)
      const uint32_t sba = ldsaddr(&scr[n][g]);
      uint32_t sbv[2];
      sbv[0] = dsu8o<0>(sba);
      const uint32_t qb = q8l;  // ldsaddr(&q8[0][0][0]) + 16 L
      v4u kc[2], qa[2][2];
      kc[0] = ds128(kv0 + kbq);
      qa[0][0] = ds128o<0>(qb);
      qa[0][1] = ds128o<1024>(qb);
#define GLM53_QKS(k)                                                                                                  \
  do {                                                                                                                \
    constexpr int t_ = (k) >> 1, term_ = (k) & 1, cb_ = (k) & 1, k1_ = (k) + 1;                                       \
    if ((k) < 7) {                                                                                                    \
      if (term_ == 1) {                                                                                               \
        kc[(t_ + 1) & 1] = ds128(kv0 + (kbq ^ (uint32_t)(64 * (t_ + 1))));                                            \
        sbv[(t_ + 1) & 1] = dsu8o<4 * (t_ + 1)>(sba);                                                                 \
      }                                                                                                               \
      qa[cb_ ^ 1][0] = ds128o<(k1_ & 1) * 8192 + (2 * (k1_ >> 1)) * 1024>(qb);                                        \
      qa[cb_ ^ 1][1] = ds128o<(k1_ & 1) * 8192 + (2 * (k1_ >> 1) + 1) * 1024>(qb);                                    \
      if ((k) == 0) /* also covers the prraw / prok reads issued before the pipeline */                               \
        asm volatile("s_waitcnt lgkmcnt(2)"                                                                           \
                     : "+v"(qa[cb_][0]),                                                                              \
                       "+v"(qa[cb_][1]),                                                                              \
                       "+v"(kc[t_ & 1]),                                                                              \
                       "+v"(sbv[t_ & 1]),                                                                             \
                       "+v"(prraw),                                                                                   \
                       "+v"(prok)::"memory");                                                                         \
      else if (term_ == 1)                                                                                            \
        asm volatile("s_waitcnt lgkmcnt(4)"                                                                           \
                     : "+v"(qa[cb_][0]), "+v"(qa[cb_][1]), "+v"(kc[t_ & 1]), "+v"(sbv[t_ & 1])::"memory");            \
      else                                                                                                            \
        asm volatile("s_waitcnt lgkmcnt(2)"                                                                           \
                     : "+v"(qa[cb_][0]), "+v"(qa[cb_][1]), "+v"(kc[t_ & 1]), "+v"(sbv[t_ & 1])::"memory");            \
    } else {                                                                                                          \
      asm volatile("s_waitcnt lgkmcnt(0)"                                                                             \
                   : "+v"(qa[cb_][0]), "+v"(qa[cb_][1]), "+v"(kc[t_ & 1]), "+v"(sbv[t_ & 1])::"memory");              \
    }                                                                                                                 \
    const v4u kw_ = kc[t_ & 1], a0_ = qa[cb_][0], a1_ = qa[cb_][1];                                                   \
    const v8i b_ = {(int)kw_.x, (int)kw_.y, (int)kw_.z, (int)kw_.w, 0, 0, 0, 0};                                      \
    const v8i qa_ = {(int)a0_.x, (int)a0_.y, (int)a0_.z, (int)a0_.w, (int)a1_.x, (int)a1_.y, (int)a1_.z, (int)a1_.w}; \
    s = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(b_, qa_, s, 4, 0, 0, (int)sbv[t_ & 1], t_, (int)qsp[term_]); \
  } while (0)
      GLM53_QKS(0);
      GLM53_QKS(1);
      GLM53_QKS(2);
      GLM53_QKS(3);
      GLM53_QKS(4);
      GLM53_QKS(5);
      GLM53_QKS(6);
      GLM53_QKS(7);
#undef GLM53_QKS
      // RoPE of this block (issued after its payload DMA; the 6 index loads behind it may still be in flight)
      asm volatile("s_waitcnt vmcnt(6)" : "+v"(rpf[0]), "+v"(rpf[1])::"memory");
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        U8BF rb;
        rb.q = make_uint4(rpf[m].x, rpf[m].y, rpf[m].z, rpf[m].w);
        s = __builtin_amdgcn_mfma_f32_16x16x32_bf16(rb.v, qra[m].v, s, 0, 0, 0);
      }
      const v4u okw = *(const v4u*)&kokb[16 * w + 4 * g][0];
#pragma unroll
      for (int r = 0; r < 4; ++r)
        x[r] = okw[r] == 0x01010101u ? s[r] * sm2 : kNinf_;
    }
    uint64_t badm;  // wave ballot (SGPR): != 0 -> exact two-pass fallback for this block (GLM53_PREP_SR)
    GLM53_PREP_SR(prraw, prok, badm);
    if (__builtin_expect(badm != 0ull, 0)) GLM53_FALLBACK_ROWS(0);
    // Each wave exps only its own 16 keys x 16 heads against the row-uniform reference and publishes P
    // (FP16) to LDS for all waves. A wave whose tile exceeds mh + 8 raises a flag; then (block-uniform)
    // the per-head maxima of the 4 waves are exchanged, the reference grows and P is recomputed.
    const float mx = fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3]));
    const bool needw = __builtin_amdgcn_ballot_w64(mx > mh + 8.f) != 0ull;
    float p[4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
      p[r] = __builtin_amdgcn_exp2f(x[r] - msafe);
    pl_put_p<NP>(&pl_p[0][c][16 * w + 4 * g], p);
    if (L == 0) pl_need[w] = (uint8_t)needw;
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    float al = 1.f;
    if (__builtin_amdgcn_readfirstlane(*(const uint32_t*)&pl_need[0]) != 0u) {  // block-uniform
      const float mw = xmax32(xmax16(mx));
      if (g == 0) pl_mx[c][w] = mw;
      __syncthreads();
      const float4 m4 = *(const float4*)&pl_mx[c][0];
      const float mr = fmaxf(fmaxf(m4.x, m4.y), fmaxf(m4.z, m4.w));
      const bool grow = mr > mh + 8.f;
      const float mn = grow ? mr : mh;
      const float safe = (mn == -INFINITY) ? 0.f : mn;
      al = grow ? ((mh == -INFINITY) ? 0.f : exp2f(mh - safe)) : 1.f;
      mh = mn;
      msafe = safe;
#pragma unroll
      for (int r = 0; r < 4; ++r)
        p[r] = __builtin_amdgcn_exp2f(x[r] - safe);
      pl_put_p<NP>(&pl_p[0][c][16 * w + 4 * g], p);
      if (__builtin_amdgcn_ballot_w64(grow)) {
        float alr[4];
        int Ta_ = T;
        asm volatile("" : "+v"(Ta_));
#pragma unroll
        for (int r = 0; r < 4; ++r)
          alr[r] = __shfl(al, 4 * ((Ta_ >> 4) & 3) + r);
#pragma unroll
        for (int f = 0; f < 8; ++f)
#pragma unroll
          for (int r = 0; r < 4; ++r)
            acc[f][r] *= alr[r];
      }
      __syncthreads();
    }
    lh = lh * al + ((p[0] + p[1]) + (p[2] + p[3]));  // per-lane partial (head c, 4 keys); reduced after the loop
    // PV without v_perm. ds_read_b64_tr_b4 is addressed so that lane row r of a 16-lane group reads key
    // 8g + (r & 7), feature half r >> 3: after the transpose, byte j of t.x holds feature f = 32 fp + c of
    // keys 8g + 2j (low nibble) and 8g + 2j + 1, and t.y the same keys at f + 16. One
    // v_cvt_scalef32_pk_f16_fp4 then yields the (key 2j, key 2j + 1) FP16 pair of the B operand directly.
    // Fast path: both keys decode at the pair's common scale S and the exact power-of-two ratio
    // 2^(e - m) is applied to the FP16 P A-operand (one v_pk_mul_f16 per key pair, shared by b0 / b1).
    // Fallback (wave-uniform, see GLM53_PREP_SR): each half decoded with its own key scale.
    // The FP16 P A-operand (keys 32 kk + 8g .. +7 of head c) comes from the P tile, which is stable until
    // the next block's QK (after the post-PV barrier), so the rare second pass re-reads it.
    auto pv_pass = [&]() {
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        U8H pa[NP];
#pragma unroll
        for (int tt = 0; tt < NP; ++tt)
          pa[tt].q = *(const uint4*)&pl_p[tt][c][32 * kk + 8 * g];
        v2i tra[4];  // compiler-visible ds_read_b64_tr_b4: waits are placed per use, not one lgkmcnt(0)
#pragma unroll
        for (int q = 0; q < 4; ++q)
          tra[q] = __builtin_amdgcn_ds_read_tr4_b64_v2i32(
              (__attribute__((address_space(3)))
               v2i*)(uintptr_t)(kv0 + (uint32_t)(kk * 32 * 256) + (tbq ^ (uint32_t)((4 * wu + q) * 16))));
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int fp = 4 * w + q;
          const uint32_t tx = (uint32_t)tra[q].x, ty = (uint32_t)tra[q].y;
          const uint4 w0 = *(const uint4*)&sct[fp][32 * kk + 8 * g];      // S0 S1 S2 S3
          const uint4 w1 = *(const uint4*)&sct[fp][32 * kk + 8 * g + 4];  // R0 R1 R2 R3
          const uint32_t S[4] = {w0.x, w0.y, w0.z, w0.w};
          const uint32_t R[4] = {w1.x, w1.y, w1.z, w1.w};
          U8H b0, b1, ps[NP];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float sf = __uint_as_float(S[j]);
            b0.u[j] = cvt4(tx, sf, j);
            b1.u[j] = cvt4(ty, sf, j);
#pragma unroll
            for (int tt = 0; tt < NP; ++tt)
              ps[tt].u[j] =
                  __builtin_bit_cast(uint32_t, __builtin_bit_cast(v2h, pa[tt].u[j]) * __builtin_bit_cast(v2h, R[j]));
          }
#pragma unroll
          for (int tt = 0; tt < NP; ++tt) {
            acc[2 * q] = __builtin_amdgcn_mfma_f32_16x16x32_f16(ps[tt].v, b0.v, acc[2 * q], 0, 0, 0);
            acc[2 * q + 1] = __builtin_amdgcn_mfma_f32_16x16x32_f16(ps[tt].v, b1.v, acc[2 * q + 1], 0, 0, 0);
          }
        }
      }
    };
    pv_pass();
    if (__builtin_expect(badm != 0ull, 0)) {
      // Fallback, second pass: the tile rows of this wave now get the odd keys' exponents (pass 0, the
      // even keys, was written after GLM53_PREP_SR); see GLM53_FALLBACK_ROWS.
      GLM53_FALLBACK_ROWS(1);
      pv_pass();
    }
    // All waves are done with kv[0]: fetch the next block into it, then wait. The last block leaves the
    // loop here (the epilogue only touches pl_mx / q8, whose last readers are before this barrier).
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    if (kb + 64 >= topk) break;
    {
      // Gather of block kb + 64 into kv (all waves are done with it), issued in completion-need order:
      // scale word (STORE_SCL, before the barrier), payload (this wave's QK rows), RoPE (end of QK), then
      // the index loads of block kb + 128 (next gather). VMEM loads complete in order, so each consumer
      // waits only for its own prefix.
      uint32_t Tg = (uint32_t)T;
      asm volatile("" : "+v"(Tg));
      Tg &= 255u;
      const uint32_t cg16 = ((Tg << 4) ^ (Tg & 48u)) & 0xF0u;  // 16 (c ^ g)
      // index loads issued one block ago
      asm volatile("s_waitcnt vmcnt(0)"
                   : "+v"(ip[0]), "+v"(ip[1]), "+v"(ip[2]), "+v"(ip[3]), "+v"(irn), "+v"(isc)::"memory");
      pok = (uint32_t)isc < capu;
      psc = gld32<0>(SC, umad24(umin32((uint32_t)isc, capm1), ss_u, (Tg << 2) & 12u));
#pragma unroll
      for (int i = 0; i < 4; ++i)
        __builtin_amdgcn_global_load_lds(
            const_cast<uint8_t*>(PAY + umad24(umin32((uint32_t)ip[i], capm1), ps_u, cg16 ^ (uint32_t)(64 * i))),
            AS3(&kv[0][(4 * wu + i) * 4][0]),
            16,
            0,
            0);
      {
        const uint32_t rpo_ = umad24(umin32((uint32_t)irn, capm1), rs2_u, Tg & 48u);
        rpf[0] = gld128<0>(ROPEB, rpo_);
        rpf[1] = gld128<64>(ROPEB, rpo_);
      }
      {
        // index loads of block kb + 128, clamped into the row (a clamped block is never gathered)
        const uint32_t ipo4 = (Tg >> 2) & 12u, irno4 = (Tg << 2) & 60u, isco4 = Tg & 60u;
        const int* inxw_ = irow + min(kb + 128, topk - 64) + 16 * wu;
        ip[0] = (int)gld32<0>(inxw_, ipo4);
        ip[1] = (int)gld32<16>(inxw_, ipo4);
        ip[2] = (int)gld32<32>(inxw_, ipo4);
        ip[3] = (int)gld32<48>(inxw_, ipo4);
        irn = (int)gld32<0>(inxw_, irno4);
        isc = (int)gld32<0>(inxw_, isco4);
      }
    }
    asm volatile("s_waitcnt vmcnt(12)" : "+v"(psc)::"memory");  // scale word only
    GLM53_STORE_SCL();
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    // this wave's payload rows (its QK reads only what it DMA'd); RoPE and index loads stay in flight
    asm volatile("s_waitcnt vmcnt(8)" ::: "memory");
  }
  // drain the (clamped) index loads of the last gather before the epilogue reuses their registers
  asm volatile("s_waitcnt vmcnt(0)"
               : "+v"(ip[0]),
                 "+v"(ip[1]),
                 "+v"(ip[2]),
                 "+v"(ip[3]),
                 "+v"(irn),
                 "+v"(isc),
                 "+v"(rpf[0]),
                 "+v"(rpf[1]),
                 "+v"(psc)::"memory");
  lh = xsum32(xsum16(lh));  // head c, this wave's keys
  if (g == 0) pl_mx[c][w] = lh;
  __syncthreads();
  {
    const float4 l4 = *(const float4*)&pl_mx[c][0];
    lh = (l4.x + l4.y) + (l4.z + l4.w);
  }
  if (SPLIT) {
    const long row = (long)token * nsplit + split;
    uint16_t* stg = stg_;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const float lr = __shfl(lh, 4 * g + r);
      const float il = lr > 0.f ? 1.f / lr : 0.f;
#pragma unroll
      for (int f = 0; f < 8; ++f)
        stg[(4 * g + r) * 512 + 128 * w + 16 * (f ^ g) + c] = __builtin_bit_cast(uint16_t, (__bf16)(acc[f][r] * il));
    }
    __syncthreads();
    {
      const int hr = T >> 4, cq = (T & 15) * 32, sw = ((hr >> 2) & 3) << 4;
      v4u* dv = (v4u*)(PART + (row * 16 + hr) * 512 + cq);
#pragma unroll
      for (int k = 0; k < 4; ++k)
        dv[k] = *(const v4u*)(stg + hr * 512 + ((cq + 8 * k) ^ sw));
    }
    if (w == 0 && L < 16) {
      STAT[(row * 16 + L) * 2] = mh;
      STAT[(row * 16 + L) * 2 + 1] = lh;
    }
    return;
  }
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int head = 4 * g + r;
    const float mr = __shfl(mh, head);
    float l = __shfl(lh, head);
    float factor = 1.f;
    if (HAS_SINK) {
      const float sk = SINK[head] * 1.4426950408889634f;
      const float mf = fmaxf(mr, sk);
      const float sf = (mf == -INFINITY) ? 0.f : mf;
      factor = (mr == -INFINITY) ? 0.f : exp2f(mr - sf);
      l = l * factor + exp2f(sk - sf);
    }
    const float inv = l > 0.f ? factor / l : 0.f;
#pragma unroll
    for (int f = 0; f < 8; ++f)
      stg_[head * 512 + 128 * w + 16 * (f ^ g) + c] = __builtin_bit_cast(uint16_t, (__bf16)(acc[f][r] * inv));
  }
  __syncthreads();
  {
    const int hr = T >> 4, cq = (T & 15) * 32, sw = ((hr >> 2) & 3) << 4;
    v4u* dv = (v4u*)(OUT + token * out_t + (long)hr * oh + cq);
#pragma unroll
    for (int k = 0; k < 4; ++k)
      dv[k] = *(const v4u*)(stg_ + hr * 512 + ((cq + 8 * k) ^ sw));
  }
}

// Split-K merge of the lane-order partials of glm53_mx_prefill / glm53_mx_decode_split: unnormalized BF16
// accumulators (row element
// ((head * 4 + w) * 16 + c) * 8 + f = feature 128 w + 16 f + c) and FP32 (m, l). One wave per (query, head);
// lane t = 16 w + c owns features 128 w + 16 f + c (f = 0..7): one 16 B load per split, all issued at once.
// out = sum_s 2^(m_s - M) acc_s / (sum_s 2^(m_s - M) l_s [+ sink]).
template <bool HAS_SINK, int NS, int AFF>
__global__ __launch_bounds__(64) void glm53_mx_merge(
    const uint16_t* __restrict__ PART,
    const float* __restrict__ STAT,
    const float* __restrict__ SINK,
    uint16_t* __restrict__ OUT,
    long out_t,
    long oh,
    int ns,
    int ntok) {
  asm volatile("" ::"s"(PART), "s"(STAT), "s"(OUT), "s"(out_t), "s"(oh), "s"(ns));
  if (HAS_SINK) asm volatile("" ::"s"(SINK));
  int token, head;
  if (AFF) {  // same query order as the split kernel (runs of AFF queries, run r on XCD r % 8)
    const int x_ = blockIdx.x & 7, k_ = blockIdx.x >> 3, r_ = k_ >> 4;
    head = k_ & 15;
    token = ((r_ / AFF) * 8 + x_) * AFF + (r_ % AFF);
    if (token >= ntok) return;
  } else {
    token = blockIdx.x;
    head = blockIdx.y;
  }
  const int t = threadIdx.x;
  const long base = (long)token * ns;
  const int sl_ = t & (NS - 1);
  const v2f stv = *(const v2f*)(STAT + ((base + (sl_ < ns ? sl_ : 0)) * 16 + head) * 2);
  v4u pvs[NS];
#pragma unroll
  for (int s = 0; s < NS; ++s) {
    const int sc_ = s < ns ? s : 0;
    pvs[s] = *(const v4u*)(PART + ((base + sc_) * 16 + head) * 512 + t * 8);
  }
  const float skr = HAS_SINK ? SINK[head] : 0.f;
  float ms[NS], ls[NS];
  float M = -INFINITY;
#pragma unroll
  for (int s = 0; s < NS; ++s) {
    const float m_ = __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(stv[0]), s));
    ms[s] = s < ns ? m_ : -INFINITY;
    ls[s] = __uint_as_float(__builtin_amdgcn_readlane(__float_as_uint(stv[1]), s));
    M = fmaxf(M, ms[s]);
  }
  float sk = 0.f;
  if (HAS_SINK) {
    sk = skr * 1.4426950408889634f;
    M = fmaxf(M, sk);
  }
  const float safe = (M == -INFINITY) ? 0.f : M;
  float l = HAS_SINK ? exp2f(sk - safe) : 0.f;
  float wg[NS];
#pragma unroll
  for (int s = 0; s < NS; ++s) {
    const float e_ = exp2f(ms[s] - safe);
    wg[s] = (ms[s] == -INFINITY) ? 0.f : e_;
    l += wg[s] * ls[s];
  }
  float o[8];
#pragma unroll
  for (int f = 0; f < 8; ++f)
    o[f] = 0.f;
#pragma unroll
  for (int s = 0; s < NS; ++s) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      o[2 * j] += wg[s] * __uint_as_float(pvs[s][j] << 16);
      o[2 * j + 1] += wg[s] * __uint_as_float(pvs[s][j] & 0xFFFF0000u);
    }
  }
  const float inv = l > 0.f ? 1.f / l : 0.f;
  uint16_t* dst = OUT + token * out_t + (long)head * oh + 128 * (t >> 4) + (t & 15);
#pragma unroll
  for (int f = 0; f < 8; ++f)
    dst[16 * f] = __builtin_bit_cast(uint16_t, (__bf16)(o[f] * inv));
}

template <bool HAS_SINK, int AFF>
static void launch_merge(
    int ns,
    int ntok,
    hipStream_t st,
    const uint16_t* part,
    const float* stat,
    const float* sink,
    uint16_t* out,
    long out_t,
    long oh) {
  dim3 grid = AFF ? dim3((unsigned)(8 * AFF * ((ntok + 8 * AFF - 1) / (8 * AFF)) * 16)) : dim3(-ntok, 16), block(64);
  if (ns <= 4)
    hipLaunchKernelGGL(
        (glm53_mx_merge<HAS_SINK, 4, AFF>), grid, block, 0, st, part, stat, sink, out, out_t, oh, ns, ntok);
  else if (ns <= 8)
    hipLaunchKernelGGL(
        (glm53_mx_merge<HAS_SINK, 8, AFF>), grid, block, 0, st, part, stat, sink, out, out_t, oh, ns, ntok);
  else if (ns <= 16)
    hipLaunchKernelGGL(
        (glm53_mx_merge<HAS_SINK, 16, AFF>), grid, block, 0, st, part, stat, sink, out, out_t, oh, ns, ntok);
  else
    hipLaunchKernelGGL(
        (glm53_mx_merge<HAS_SINK, 32, AFF>), grid, block, 0, st, part, stat, sink, out, out_t, oh, ns, ntok);
}

}  // namespace dsa_gfx950::mxfp4_sparse_mla

struct GLM53MXFP4SparseMLAKernel {
  /// Sparse MLA over a packed MXFP4 NoPE cache plus BF16 RoPE cache. kernel: 0 prefill, 1 decode.
  /// An empty sink tensor means no attention sink; part/stat hold split partials when nsplit > 1.
  static void
  run(const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView qr,
      const tvm::ffi::TensorView pay,
      const tvm::ffi::TensorView sc,
      const tvm::ffi::TensorView rope,
      const tvm::ffi::TensorView idx,
      const tvm::ffi::TensorView sink,
      const tvm::ffi::TensorView out,
      double sm,
      int64_t dec,
      int64_t nsplit,
      const tvm::ffi::TensorView part,
      const tvm::ffi::TensorView stat) {
    using namespace host;
    using namespace dsa_gfx950::mxfp4_sparse_mla;
    const int n = q.size(0), H = q.size(1), topk = idx.size(1);
    if (n == 0) return;
    RuntimeCheck(
        H == 16 && topk % 64 == 0 && nsplit >= 1 && nsplit <= 32 && nsplit <= topk / 64 && q.stride(2) == 1 &&
            qr.stride(2) == 1 && out.stride(2) == 1,
        "invalid GLM-5.3 MXFP4 attention geometry");
    RuntimeCheck(
        pay.stride(0) % 16 == 0 && sc.stride(0) % 16 == 0 && rope.stride(0) % 8 == 0,
        "GLM-5.3 MXFP4 attention needs 16-byte aligned cache rows");
    RuntimeCheck(
        (long)pay.size(0) * pay.stride(0) < (1L << 32) && (long)pay.size(0) * rope.stride(0) * 2 < (1L << 32) &&
            (long)pay.size(0) * sc.stride(0) < (1L << 32),
        "GLM-5.3 MXFP4 attention uses 32-bit pool offsets");
    RuntimeCheck(dec == 0 || dec == 1, "unknown GLM-5.3 MXFP4 kernel id ", dec);
    // XCD-affine block order for split batches up to 128 queries (split partials stay in one L2; for n < 8 it
    // also keeps every split of a query on one XCD); plain order otherwise.
    const bool sp = nsplit > 1;
    const bool affine = sp && n <= 128;
    // Prefill-role (verify) split launches put runs of grp consecutive queries on one XCD: the verify rows
    // of one request share most of their indices, so their gathers then go through one L2. The run length
    // is the largest of 4 / 2 / 1 that does not raise the per-XCD block count above one block per CU
    // (32 CUs per XCD), or above what single queries already need (at most 2 blocks per CU). Up to 8
    // queries, spreading their few blocks over more XCDs wins (measured), so they keep runs of 1.
    int grp = 1;
    if (affine && dec == 0 && n > 8) {
      const auto per_xcd = [&](int r) { return r * ((n + 8 * r - 1) / (8 * r)) * (int)nsplit; };
      const int lim = per_xcd(1) <= 32 ? 32 : 64;
      grp = per_xcd(4) <= lim ? 4 : per_xcd(2) <= lim ? 2 : 1;
    }
    const int ntok = affine ? n : -n;
    dim3 grid = affine ? dim3((unsigned)(8 * grp * ((n + 8 * grp - 1) / (8 * grp)) * nsplit)) : dim3(n, nsplit),
         block(256);
    if (sp)
      RuntimeCheck(
          part.numel() >= (long)n * nsplit * 16 * 512 && stat.numel() >= (long)n * nsplit * 32,
          "GLM-5.3 MXFP4 split workspace is too small");
    const hipStream_t st = LaunchKernel::resolve_device(q.device());
    const float sm2 = (float)(sm * 1.4426950408889634);
    const bool hs = sink.numel() > 0;
    const float* sink_p = hs ? (const float*)sink.data_ptr() : nullptr;
    uint16_t* part_p = sp ? (uint16_t*)part.data_ptr() : nullptr;
    float* stat_p = sp ? (float*)stat.data_ptr() : nullptr;
    uint16_t* out_p = (uint16_t*)out.data_ptr();
#define GLM53_ARGS                                                                                                \
  (const uint16_t*)q.data_ptr(), (const uint16_t*)qr.data_ptr(), (const uint8_t*)pay.data_ptr(),                  \
      (const uint8_t*)sc.data_ptr(), (const uint16_t*)rope.data_ptr(), (const int*)idx.data_ptr(), sink_p, out_p, \
      (long)q.stride(0), (long)q.stride(1), (long)qr.stride(0), (long)qr.stride(1), (long)pay.stride(0),          \
      (long)sc.stride(0), (long)rope.stride(0), (long)idx.stride(0), (long)out.stride(0), (long)out.stride(1),    \
      (int)pay.size(0), topk, sm2, (int)nsplit, part_p, stat_p, ntok
#define GLM53_LAUNCH_SPLIT(K)                                                         \
  do {                                                                                \
    if (affine)                                                                       \
      hipLaunchKernelGGL((K<false, 1, true, true>), grid, block, 0, st, GLM53_ARGS);  \
    else                                                                              \
      hipLaunchKernelGGL((K<false, 1, true, false>), grid, block, 0, st, GLM53_ARGS); \
  } while (0)
    if (sp) {
      const long out_t = out.stride(0), oh = out.stride(1);
      if (dec == 1)
        GLM53_LAUNCH_SPLIT(glm53_mx_decode_split);
      else if (grp == 4)
        hipLaunchKernelGGL((glm53_mx_prefill<false, 1, true, 4>), grid, block, 0, st, GLM53_ARGS);
      else if (grp == 2)
        hipLaunchKernelGGL((glm53_mx_prefill<false, 1, true, 2>), grid, block, 0, st, GLM53_ARGS);
      else
        GLM53_LAUNCH_SPLIT(glm53_mx_prefill);
      if (grp == 4 && hs)
        launch_merge<true, 4>((int)nsplit, ntok, st, part_p, stat_p, sink_p, out_p, out_t, oh);
      else if (grp == 4)
        launch_merge<false, 4>((int)nsplit, ntok, st, part_p, stat_p, nullptr, out_p, out_t, oh);
      else if (grp == 2 && hs)
        launch_merge<true, 2>((int)nsplit, ntok, st, part_p, stat_p, sink_p, out_p, out_t, oh);
      else if (grp == 2)
        launch_merge<false, 2>((int)nsplit, ntok, st, part_p, stat_p, nullptr, out_p, out_t, oh);
      else if (hs && affine)
        launch_merge<true, 1>((int)nsplit, ntok, st, part_p, stat_p, sink_p, out_p, out_t, oh);
      else if (hs)
        launch_merge<true, 0>((int)nsplit, ntok, st, part_p, stat_p, sink_p, out_p, out_t, oh);
      else if (affine)
        launch_merge<false, 1>((int)nsplit, ntok, st, part_p, stat_p, nullptr, out_p, out_t, oh);
      else
        launch_merge<false, 0>((int)nsplit, ntok, st, part_p, stat_p, nullptr, out_p, out_t, oh);
    } else if (dec == 1 && hs) {
      hipLaunchKernelGGL((glm53_mx_decode_split<true, 1, false>), grid, block, 0, st, GLM53_ARGS);
    } else if (dec == 1) {
      hipLaunchKernelGGL((glm53_mx_decode_split<false, 1, false>), grid, block, 0, st, GLM53_ARGS);
    } else if (hs) {
      hipLaunchKernelGGL((glm53_mx_prefill_long<true, 1, false>), grid, block, 0, st, GLM53_ARGS);
    } else {
      hipLaunchKernelGGL((glm53_mx_prefill_long<false, 1, false>), grid, block, 0, st, GLM53_ARGS);
    }
#undef GLM53_LAUNCH_SPLIT
#undef GLM53_ARGS
    RuntimeDeviceCheck();
  }
};

}  // namespace sglang
