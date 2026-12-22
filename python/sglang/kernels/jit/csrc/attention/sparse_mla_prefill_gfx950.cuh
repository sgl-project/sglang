// DSA sparse MLA prefill on gfx950 for fp8_ds_mla KV rows (656 B: 512 fp8 e4m3 NoPE,
// 4 fp32 per-128 scales, 64 bf16 RoPE), H <= 16 heads.
//
// Default path (kUseFp8=true): fused register-only BF16 -> MXFP8 Q quantization in the prologue +
// native gfx950 v_mfma_scale_f32_16x16x128_f8f6f4 for QK (2x MFMA throughput, zero QK dequant),
// BF16 MFMA for RoPE, and software-pipelined ds_read_b64_tr_b8 FP8-V PV with exact fp32 group
// scales. Set SGLANG_ROCM_SPARSE_MLA_PREFILL_FP8=0 for the BF16 QK fallback path.
//
// One CTA per query token, 4 waves. Wave w owns NoPE scale group w (dims [128w, 128w+128)):
// it computes that group's QK partial and that group's 128 output dims, so no wave repeats
// another's dot or fp8 convert. The 4 QK partials of a 32-key tile are summed through LDS.
// QK runs as S^T = K Q^T and PV as O^T = V^T P^T so that every lane owns one head
// (lane % 16): softmax stats, P and the output accumulator never change lanes.
//
// LDS KV tiles pad +128 B between keys 0..15 and keys 16..31 (global KV stride stays 656 B) so
// ds_read_b128 (QK/RoPE) and ds_read_b64_tr_b8 (PV) are 1-way bank-conflict-free on gfx950
// 64-bank LDS while keeping total LDS at 50.7 KiB (bpsm = 3). In prefill (!kSplit), a CTA-uniform
// 64-tile validity bitmask skips all-(-1) causal padding tiles before issuing DMA or MFMA.
//
// kSplit (decode / verify batches too small to fill the GPU one row per CTA): grid.y CTAs share
// a row, each over a contiguous range of its key tiles, and leave the unnormalized output, the
// running max and the row sum in fp32 for sparse_mla_split_combine_kernel.
#pragma once

#include <sgl_kernel/tensor.h>  // For TensorMatcher, SymbolicSize, SymbolicDevice
#include <sgl_kernel/utils.h>   // For RuntimeCheck

#include <sgl_kernel/utils.cuh>  // For LaunchKernel, SGL_DEVICE

#include <hip/hip_runtime.h>
#include <tvm/ffi/container/tensor.h>

#include <climits>
#include <cstdint>

namespace sglang {
namespace sparse_mla_prefill_gfx950 {

typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));
typedef __bf16 bf16x2 __attribute__((ext_vector_type(2)));
typedef float floatx4 __attribute__((ext_vector_type(4)));
typedef int intx2 __attribute__((ext_vector_type(2)));
typedef int i32x4 __attribute__((ext_vector_type(4)));
typedef int i32x8 __attribute__((ext_vector_type(8)));
typedef __attribute__((address_space(3))) intx2 lds_intx2;
typedef unsigned uintx2 __attribute__((ext_vector_type(2)));

constexpr int kDv = 512;
constexpr int kRow = 656;       // Global KV row stride in bytes (unchanged)
constexpr int kHalfPad = 128;   // LDS pad between keys 0..15 and 16..31 -> 1-way conflict-free on gfx950 64-bank LDS
constexpr int kScaleOff = 512;
constexpr int kRopeOff = 528;
constexpr int kKeys = 32;  // keys per tile
constexpr int kWaves = 4;
constexpr int kThreads = 64 * kWaves;
constexpr int kLdsTileBytes = kKeys * kRow + kHalfPad;  // 21,120 B per stage
constexpr int kRowChunks = kRow / 16;  // 41 16-B chunks per row
constexpr int kRowsPerWave = kKeys / kWaves;
constexpr int kStages = 2;  // KV tiles in flight

struct Params {
  const __bf16* q_nope;
  const __bf16* q_rope;
  const uint8_t* kv;
  const int32_t* idx;
  int64_t kv_rows;  // KV pool row count; rows are addressed with 64-bit pointers
  __bf16* out;
  float* lse;
  int64_t sqn_t, sqn_h, sqr_t, sqr_h;  // element strides
  int H;
  int topk;
  float qk_scale;  // sm_scale * log2(e)
  int store_lse;
  // kSplit: [T, splits, H, 512] fp32 partial outputs and [T, splits, H] fp32 (max, sum), log2
  float* part_acc;
  float* part_m;
  float* part_l;
  int32_t* barrier;  // kFusedCombine: [T, 32] int32 zero-in/zero-out per-row (arr, dep)
  int tiles_per_split;
  // kDcpRemap: on-the-fly ragged -> all-gathered DCP KV slot remap (zero de-interleave)
  const int32_t* dcp_kv_start;   // [T] request ragged KV start offset
  const int32_t* dcp_slot_base;  // [T] request per-rank slot base
  int dcp_mask;                  // dcp_size - 1 (power of 2)
  int dcp_shift;                 // log2(dcp_size)
  int dcp_num_slots;             // total slots per rank in gathered buffer
};

SGL_DEVICE float bf16_lo(uint32_t w) {
  return __uint_as_float(w << 16);
}
SGL_DEVICE float bf16_hi(uint32_t w) {
  return __uint_as_float(w & 0xFFFF0000u);
}
SGL_DEVICE float clamp_fp8(float v) {
  return fminf(fmaxf(v, -448.0f), 448.0f);
}
// Smallest power of two >= v, biased by +127 (UE8M0 in [1, 254]).
SGL_DEVICE uint32_t e8m0_ceil(float v) {
  const uint32_t b = __float_as_uint(v);
  int e = static_cast<int>((b >> 23) & 0xFFu) + ((b & 0x7FFFFFu) != 0 ? 1 : 0);
  e = e < 1 ? 1 : (e > 254 ? 254 : e);
  return static_cast<uint32_t>(e);
}
SGL_DEVICE float rcp_pow2_e8m0(uint32_t code) {
  return code <= 253u ? __uint_as_float((254u - code) << 23) : 0x1p-127f;
}
// Quantize 32 contiguous bf16 channels held by one lane into 32 OCP E4M3FN bytes + UE8M0 scale.
SGL_DEVICE void quant32_bf16_to_mxfp8(
    const i32x4& x0,
    const i32x4& x1,
    const i32x4& x2,
    const i32x4& x3,
    i32x8& out_fp8,
    uint32_t& out_code) {
  const uint32_t w[16] = {
      static_cast<uint32_t>(x0[0]), static_cast<uint32_t>(x0[1]),
      static_cast<uint32_t>(x0[2]), static_cast<uint32_t>(x0[3]),
      static_cast<uint32_t>(x1[0]), static_cast<uint32_t>(x1[1]),
      static_cast<uint32_t>(x1[2]), static_cast<uint32_t>(x1[3]),
      static_cast<uint32_t>(x2[0]), static_cast<uint32_t>(x2[1]),
      static_cast<uint32_t>(x2[2]), static_cast<uint32_t>(x2[3]),
      static_cast<uint32_t>(x3[0]), static_cast<uint32_t>(x3[1]),
      static_cast<uint32_t>(x3[2]), static_cast<uint32_t>(x3[3]),
  };
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    amax = fmaxf(amax, fmaxf(fabsf(bf16_lo(w[i])), fabsf(bf16_hi(w[i]))));
  }
  const uint32_t code = e8m0_ceil(fmaxf(amax, 1e-30f) * (1.0f / 448.0f));
  out_code = code;
  const float inv = rcp_pow2_e8m0(code);
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    const float a = clamp_fp8(bf16_lo(w[2 * q]) * inv);
    const float b = clamp_fp8(bf16_hi(w[2 * q]) * inv);
    const float c = clamp_fp8(bf16_lo(w[2 * q + 1]) * inv);
    const float d = clamp_fp8(bf16_hi(w[2 * q + 1]) * inv);
    int pk = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(c, d, pk, true);
    out_fp8[q] = pk;
  }
}

SGL_DEVICE bf16x8 cvt_fp8x8(intx2 v) {
  const bf16x2 a = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(v[0], 1.0f, false);
  const bf16x2 b = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(v[0], 1.0f, true);
  const bf16x2 c = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(v[1], 1.0f, false);
  const bf16x2 d = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(v[1], 1.0f, true);
  return bf16x8{a[0], a[1], b[0], b[1], c[0], c[1], d[0], d[1]};
}

// __syncthreads() fences all memory, i.e. also waits for the next tile's LDS DMA; the loop
// only needs this wave's LDS stores done (DMA completion is waited for explicitly).
SGL_DEVICE void lds_barrier() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();
}

SGL_DEVICE floatx4 mfma(bf16x8 a, bf16x8 b, floatx4 c) {
  return __builtin_amdgcn_mfma_f32_16x16x32_bf16(a, b, c, 0, 0, 0);
}

SGL_DEVICE floatx4 mfma_fp8_scale(i32x8 a, i32x8 b, floatx4 c, uint32_t sa, uint32_t sb) {
  return __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(
      a, b, c, 0, 0, 0, static_cast<int>(sa), 0, static_cast<int>(sb));
}

constexpr int kBufferConfig = 0x00020000;  // gfx950 raw buffer descriptor word 3
constexpr int kXcds = 8;
constexpr int64_t kMaxFast32Rows = int64_t{0x7FFFFFFF} / kRow;  // 3,273,603 rows (2.147 GiB)

// Max / sum with the lanes 32 and 16 apart, without going through LDS.
SGL_DEVICE float xmax32(float x) {
  const uintx2 r = __builtin_amdgcn_permlane32_swap(__float_as_uint(x), __float_as_uint(x), false, true);
  return fmaxf(__uint_as_float(r[0]), __uint_as_float(r[1]));
}
SGL_DEVICE float xmax16(float x) {
  const uintx2 r = __builtin_amdgcn_permlane16_swap(__float_as_uint(x), __float_as_uint(x), false, true);
  return fmaxf(__uint_as_float(r[0]), __uint_as_float(r[1]));
}
SGL_DEVICE float xsum32(float x) {
  const uintx2 r = __builtin_amdgcn_permlane32_swap(__float_as_uint(x), __float_as_uint(x), false, true);
  return __uint_as_float(r[0]) + __uint_as_float(r[1]);
}
SGL_DEVICE float xsum16(float x) {
  const uintx2 r = __builtin_amdgcn_permlane16_swap(__float_as_uint(x), __float_as_uint(x), false, true);
  return __uint_as_float(r[0]) + __uint_as_float(r[1]);
}

// kStages tiles of KV rows live in LDS; wave w fetches rows [8w, 8w + 8) of each tile with
// LDS DMA (lanes 0..40 move one 16-B chunk each), addressed from wave-uniform indices.
template <bool kSplit, bool kFusedCombine = false, bool kDcpRemap = false, bool kFast32 = false, bool kUseFp8 = true>
__global__ __launch_bounds__(kThreads, 3) void sparse_mla_prefill_kernel(const Params p) {
  __shared__ __attribute__((aligned(16))) uint8_t s_kv[kStages][kLdsTileBytes];
  __shared__ __attribute__((aligned(16))) float s_mask[kStages][kKeys];  // 0 or -inf per key
  __shared__ floatx4 s_red[kWaves][2][64];
  __shared__ uint64_t s_tile_valid[kWaves];

  // Blocks go round-robin over the 8 XCDs; give each XCD a contiguous token range so that
  // neighbouring tokens, whose top-k sets overlap, share that XCD's L2.
  int t;
  {
    const int T = static_cast<int>(gridDim.x);
    const int q = T / kXcds;
    const int b = static_cast<int>(blockIdx.x);
    t = b < q * kXcds ? (b % kXcds) * q + b / kXcds : b;
  }
  const int tid = threadIdx.x;
  // = NoPE scale group. Wave-uniform in an SGPR: MFMA ignores EXEC, so a branch on a value
  // the compiler thinks divergent would run both sides' MFMAs.
  const int w = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int l = tid & 63;
  const int n = l & 15;  // head
  const int g = l >> 4;
  // this CTA's key tiles: [j0, j0 + ntiles)
  int j0 = 0;
  int ntiles = (p.topk + kKeys - 1) / kKeys;
  if constexpr (kSplit) {
    j0 = static_cast<int>(blockIdx.y) * p.tiles_per_split;
    ntiles = max(0, min(ntiles - j0, p.tiles_per_split));
  }
  const int32_t* idx_row = p.idx + static_cast<int64_t>(t) * p.topk;
  const int dcp_kv_start = kDcpRemap ? __builtin_amdgcn_readfirstlane(p.dcp_kv_start[t]) : 0;
  const int dcp_slot_base = kDcpRemap ? __builtin_amdgcn_readfirstlane(p.dcp_slot_base[t]) : 0;

  // Q^T as the QK B operand: col = head n.
  // kUseFp8=true: register-only BF16 -> MXFP8 quant + ds_bpermute for 16x16x128 FP8 MFMA.
  // kUseFp8=false: BF16 Q^T for 16x16x32 BF16 MFMA fallback.
  const bf16x8 zero8 = {};
  const bool head_ok = n < p.H;
  bf16x8 qn_bf16[4];
  i32x8 qn_fp8 = {};
  uint32_t scale_q = 127u;
  bf16x8 qr = zero8;
  const int rks = w & 1;   // this wave's RoPE k-step
  const int rnb = w >> 1;  // ... and key half
  {
    if constexpr (kUseFp8) {
      const i32x4 z4 = {0, 0, 0, 0};
      const __bf16* qnp = p.q_nope + t * p.sqn_t + n * p.sqn_h + w * 128 + g * 32;
      i32x4 x0 = z4, x1 = z4, x2 = z4, x3 = z4;
      if (head_ok) {
        const i32x4* src = reinterpret_cast<const i32x4*>(qnp);
        x0 = src[0];
        x1 = src[1];
        x2 = src[2];
        x3 = src[3];
      }
      i32x8 q_raw;
      quant32_bf16_to_mxfp8(x0, x1, x2, x3, q_raw, scale_q);
      // gfx950 mfma_scale_f32_16x16x128_f8f6f4 maps lane (n, g)'s data to
      // v[0..3] = K[g*16..g*16+15], v[4..7] = K[64+g*16..64+g*16+15], while
      // lane (n, g)'s scale applies to MXFP8 block g = K[g*32..g*32+31].
      const int src0 = (((g >> 1) << 4) | n) << 2;
      const int src1 = (((2 + (g >> 1)) << 4) | n) << 2;
      const bool take_hi = (g & 1) != 0;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int lo0 = __builtin_amdgcn_ds_bpermute(src0, q_raw[i]);
        const int hi0 = __builtin_amdgcn_ds_bpermute(src0, q_raw[4 + i]);
        qn_fp8[i] = take_hi ? hi0 : lo0;
        const int lo1 = __builtin_amdgcn_ds_bpermute(src1, q_raw[i]);
        const int hi1 = __builtin_amdgcn_ds_bpermute(src1, q_raw[4 + i]);
        qn_fp8[4 + i] = take_hi ? hi1 : lo1;
      }
    } else {
      const __bf16* qp = p.q_nope + t * p.sqn_t + n * p.sqn_h + w * 128 + g * 8;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks)
        qn_bf16[ks] = head_ok ? *reinterpret_cast<const bf16x8*>(qp + ks * 32) : zero8;
    }
    if (head_ok) qr = *reinterpret_cast<const bf16x8*>(p.q_rope + t * p.sqr_t + n * p.sqr_h + rks * 32 + g * 8);
  }

  // Fast 32-bit buffer descriptor when kv_rows * kRow <= 2^31 - 1; 64-bit per-row descriptor otherwise.
  const uint32_t kv_bytes_u32 = kFast32 ? static_cast<uint32_t>(p.kv_rows * kRow) : 0u;
  const uint32_t kv_rows_u32 = kFast32 ? static_cast<uint32_t>(p.kv_rows) : 0u;
  const __amdgpu_buffer_rsrc_t rsrc_kv32 =
      __builtin_amdgcn_make_buffer_rsrc(const_cast<uint8_t*>(p.kv), 0, kv_bytes_u32, kBufferConfig);
  const __amdgpu_buffer_rsrc_t rsrc_none =
      __builtin_amdgcn_make_buffer_rsrc(const_cast<uint8_t*>(p.kv), 0, 0, kBufferConfig);
  const uint32_t lds_kv0 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&s_kv[0][0]));
  const uint32_t wave_half_pad = (w >= 2) ? static_cast<uint32_t>(kHalfPad) : 0u;
  const uint32_t voff_lane = static_cast<uint32_t>(l * 16);

  // Online softmax state for head n (identical in all 4 waves), log2 domain.
  float m_i = -INFINITY;
  float l_i = 0.0f;  // this lane's partial row sum; summed over the 4 lane groups at the end
  floatx4 acc[8];
#pragma unroll
  for (int nb = 0; nb < 8; ++nb)
    acc[nb] = floatx4{0, 0, 0, 0};

  // PV A operand via ds_read_b64_tr_b8: within a 16-lane group, result lane i element j is
  // byte (i & 7) of source lane (2j + (i >> 3)). Source lane s therefore points at key
  // K_g[s >> 1], byte (s & 1) * 8 of the 16-dim block; K_g = {4g..4g+3, 16+4g..16+4g+3} are
  // the keys this lane holds in the QK C layout.
  const int v_j = n >> 1;
  const int v_key = v_j < 4 ? g * 4 + v_j : 16 + g * 4 + (v_j - 4);
  const int v_off = v_key * kRow + (v_key >= 16 ? kHalfPad : 0) + w * 128 + (n & 1) * 8;

  auto compute_tile = [&](int stage) {
    const uint8_t* kvs = s_kv[stage];

    // ---- QK partial over this wave's 128 NoPE dims: S^T[key, head] ----
    floatx4 c0 = {0, 0, 0, 0}, c1 = {0, 0, 0, 0};
    if constexpr (kUseFp8) {
      // Native MXFP8 16x16x128 scaled MFMA: K uses unit hardware scale (127 = 2^0) and applies
      // exact fp32 group scales sc0/sc1 below (bit-exact for power-of-two AND exact for arbitrary fp32).
      const uint8_t* r0 = kvs + n * kRow + w * 128 + g * 16;
      const uint8_t* r1 = r0 + 16 * kRow + kHalfPad;
      const i32x4 a0 = *reinterpret_cast<const i32x4*>(r0);
      const i32x4 a1 = *reinterpret_cast<const i32x4*>(r0 + 64);
      const i32x4 b0 = *reinterpret_cast<const i32x4*>(r1);
      const i32x4 b1 = *reinterpret_cast<const i32x4*>(r1 + 64);
      const i32x8 kv0 = __builtin_shufflevector(a0, a1, 0, 1, 2, 3, 4, 5, 6, 7);
      const i32x8 kv1 = __builtin_shufflevector(b0, b1, 0, 1, 2, 3, 4, 5, 6, 7);
      c0 = mfma_fp8_scale(kv0, qn_fp8, c0, 127u, scale_q);
      c1 = mfma_fp8_scale(kv1, qn_fp8, c1, 127u, scale_q);
    } else {
      const uint8_t* r0 = kvs + n * kRow + w * 128 + g * 8;
      const uint8_t* r1 = r0 + 16 * kRow + kHalfPad;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        c0 = mfma(cvt_fp8x8(*reinterpret_cast<const intx2*>(r0 + ks * 32)), qn_bf16[ks], c0);
        c1 = mfma(cvt_fp8x8(*reinterpret_cast<const intx2*>(r1 + ks * 32)), qn_bf16[ks], c1);
      }
    }
    float sc0[4], sc1[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      sc0[i] = *reinterpret_cast<const float*>(kvs + (g * 4 + i) * kRow + kScaleOff + 4 * w);
      sc1[i] = *reinterpret_cast<const float*>(kvs + (16 + g * 4 + i) * kRow + kHalfPad + kScaleOff + 4 * w);
      c0[i] *= sc0[i];
      c1[i] *= sc1[i];
    }
    {
      const bf16x8 kr = *reinterpret_cast<const bf16x8*>(
          kvs + (rnb * 16 + n) * kRow + (rnb ? kHalfPad : 0) + kRopeOff + (rks * 32 + g * 8) * 2);
      if (rnb == 0)
        c0 = mfma(kr, qr, c0);
      else
        c1 = mfma(kr, qr, c1);
    }
    s_red[w][0][l] = c0;
    s_red[w][1][l] = c1;
    lds_barrier();
    floatx4 s0 = s_red[0][0][l], s1 = s_red[0][1][l];
#pragma unroll
    for (int ww = 1; ww < kWaves; ++ww) {
      s0 += s_red[ww][0][l];
      s1 += s_red[ww][1][l];
    }

    // ---- online softmax over the tile's 32 keys for head n ----
    const floatx4 mk0 = *reinterpret_cast<const floatx4*>(&s_mask[stage][g * 4]);
    const floatx4 mk1 = *reinterpret_cast<const floatx4*>(&s_mask[stage][16 + g * 4]);
    float sv[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      sv[i] = fmaf(s0[i], p.qk_scale, mk0[i]);
      sv[4 + i] = fmaf(s1[i], p.qk_scale, mk1[i]);
    }
    float mloc =
        fmaxf(fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[2], sv[3])), fmaxf(fmaxf(sv[4], sv[5]), fmaxf(sv[6], sv[7])));
    mloc = xmax16(xmax32(mloc));
    // Lazy rescale: keep the running max unless some head's max grew by more than 2^8, so
    // p <= 256 and the accumulator is rescaled only on the rare tiles that move it.
    if (__builtin_amdgcn_ballot_w64(mloc > m_i + 8.0f) != 0) {
      const float m_new = fmaxf(m_i, mloc);
      const float alpha = __builtin_amdgcn_exp2f(m_i - (m_new == -INFINITY ? 0.0f : m_new));
      l_i *= alpha;
#pragma unroll
      for (int nb = 0; nb < 8; ++nb)
        acc[nb] *= alpha;
      m_i = m_new;
    }
    const float m_use = m_i == -INFINITY ? 0.0f : m_i;
    float psum = 0.0f;
    bf16x8 pb;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float p0 = __builtin_amdgcn_exp2f(sv[i] - m_use);
      const float p1 = __builtin_amdgcn_exp2f(sv[4 + i] - m_use);
      psum += p0 + p1;
      pb[i] = static_cast<__bf16>(p0 * sc0[i]);
      pb[4 + i] = static_cast<__bf16>(p1 * sc1[i]);
    }
    l_i += psum;

    // ---- PV over this wave's 128 output dims: O^T[dim, head], software-pipelined ds_read_b64_tr_b8 ----
    __builtin_amdgcn_sched_barrier(0);
    intx2 v_cur = __builtin_amdgcn_ds_read_tr8_b64_v2i32((lds_intx2*)(kvs + v_off));
#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      intx2 v_nxt;
      if (nb + 1 < 8) {
        v_nxt = __builtin_amdgcn_ds_read_tr8_b64_v2i32((lds_intx2*)(kvs + v_off + (nb + 1) * 16));
      }
      acc[nb] = mfma(cvt_fp8x8(v_cur), pb, acc[nb]);
      if (nb + 1 < 8) v_cur = v_nxt;
    }
  };

  if constexpr (!kSplit) {
    // Prefill path: preload 64-tile chunks (512 indices/wave = 8 VGPRs/lane) with vectorized
    // dcp_remap and a CTA-uniform 64-tile validity bitmask that skips all-(-1) causal tiles
    // cleanly before launching DMA or MFMA.
    const int sub_t_lane = l >> 3;
    const int row_w_lane = l & 7;
    auto preload_chunk = [&](int tile_base, int idx_buf[8]) -> uint64_t {
      uint64_t my_valid = 0ull;
#pragma unroll
      for (int b = 0; b < 8; ++b) {
        const int k = (tile_base + b * 8 + sub_t_lane) * kKeys + kRowsPerWave * w + row_w_lane;
        const int raw = idx_row[min(k, p.topk - 1)];
        int v = (k < p.topk) ? raw : -1;
        if constexpr (kDcpRemap) {
          if (v >= 0) {
            const int pos = v - dcp_kv_start;
            // pos < 0 preserves mask=0.0f while forcing OOB zero-fill DMA (bit-exact to baseline).
            v = (pos >= 0) ? ((pos & p.dcp_mask) * p.dcp_num_slots + dcp_slot_base + (pos >> p.dcp_shift)) : INT_MAX;
          }
        }
        idx_buf[b] = v;
        const uint64_t vmask = __builtin_amdgcn_ballot_w64(v >= 0);
        uint32_t m8 = 0u;
#pragma unroll
        for (int st = 0; st < 8; ++st) {
          if ((vmask >> (st * 8)) & 0xFFull) m8 |= (1u << st);
        }
        my_valid |= (static_cast<uint64_t>(m8) << (b * 8));
      }
      return my_valid;
    };
    auto issue_tile_ids = [&](int stage, int reg_b, int sub_t) {
      if (sub_t_lane == sub_t) {
        s_mask[stage][kRowsPerWave * w + row_w_lane] = (reg_b >= 0) ? 0.0f : -INFINITY;
      }
      if (l < kRowChunks) {
        const uint32_t stage_base = __builtin_amdgcn_readfirstlane(
            lds_kv0 + static_cast<uint32_t>(stage * kLdsTileBytes + kRowsPerWave * w * kRow) + wave_half_pad);
#pragma unroll
        for (int r = 0; r < kRowsPerWave; ++r) {
          const int id = __builtin_amdgcn_readlane(reg_b, sub_t * 8 + r);
          const uint32_t dst = __builtin_amdgcn_readfirstlane(stage_base + static_cast<uint32_t>(r * kRow));
          if constexpr (kFast32) {
            const uint32_t id_u = static_cast<uint32_t>(id);
            const uint32_t soff = (id_u < kv_rows_u32) ? (id_u * static_cast<uint32_t>(kRow)) : kv_bytes_u32;
            asm volatile(
                "s_mov_b32 m0, %1\n\t"
                "buffer_load_dwordx4 %0, %2, %3 offen lds"
                :: "v"(voff_lane), "s"(dst), "s"(rsrc_kv32), "s"(soff)
                : "memory");
          } else {
            const bool ok = (id >= 0) && (static_cast<int64_t>(id) < p.kv_rows);
            const __amdgpu_buffer_rsrc_t rsrc_row = ok
                ? __builtin_amdgcn_make_buffer_rsrc(
                      const_cast<uint8_t*>(p.kv + static_cast<int64_t>(id) * kRow), 0, kRow, kBufferConfig)
                : rsrc_none;
            const uint32_t zero_s = 0u;
            asm volatile(
                "s_mov_b32 m0, %1\n\t"
                "buffer_load_dwordx4 %0, %2, %3 offen lds"
                :: "v"(voff_lane), "s"(dst), "s"(rsrc_row), "s"(zero_s)
                : "memory");
          }
        }
      }
    };

    for (int tile_base = 0; tile_base < ntiles; tile_base += 64) {
      const int chunk_tiles = min(64, ntiles - tile_base);
      int idx_buf[8];
      const uint64_t my_valid = preload_chunk(tile_base, idx_buf);
      if (l == 0) s_tile_valid[w] = my_valid;
      lds_barrier();
      uint64_t active = s_tile_valid[0] | s_tile_valid[1] | s_tile_valid[2] | s_tile_valid[3];
      if (chunk_tiles < 64) active &= ((1ull << chunk_tiles) - 1ull);
      const uint32_t act_lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(active));
      const uint32_t act_hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(active >> 32));
      active = (static_cast<uint64_t>(act_hi) << 32) | static_cast<uint64_t>(act_lo);
      if (active == 0ull) {
        lds_barrier();
        continue;
      }
      auto get_idx_reg = [&](int b) -> int {
        const int a0 = (b & 1) ? idx_buf[1] : idx_buf[0];
        const int a1 = (b & 1) ? idx_buf[3] : idx_buf[2];
        const int a2 = (b & 1) ? idx_buf[5] : idx_buf[4];
        const int a3 = (b & 1) ? idx_buf[7] : idx_buf[6];
        const int b0 = (b & 2) ? a1 : a0;
        const int b1 = (b & 2) ? a3 : a2;
        return (b & 4) ? b1 : b0;
      };
      const int t0 = __builtin_ctzll(active);
      active &= active - 1ull;
      issue_tile_ids(0, get_idx_reg(t0 >> 3), t0 & 7);
#pragma unroll 1
      while (true) {
        // Stage 0
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        lds_barrier();
        const bool has1 = (active != 0ull);
        if (has1) {
          const int t1 = __builtin_ctzll(active);
          active &= active - 1ull;
          issue_tile_ids(1, get_idx_reg(t1 >> 3), t1 & 7);
        }
        compute_tile(0);
        if (!has1) break;

        // Stage 1
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        lds_barrier();
        const bool has2 = (active != 0ull);
        if (has2) {
          const int t2 = __builtin_ctzll(active);
          active &= active - 1ull;
          issue_tile_ids(0, get_idx_reg(t2 >> 3), t2 & 7);
        }
        compute_tile(1);
        if (!has2) break;
      }
    }
  } else {
    // Split (decode/verify) path: lightweight streaming index prefetch (small ntiles per CTA)
    // with fast 32-bit buffer descriptor when KV pool fits in 31-bit byte offsets.
    auto load_idx = [&](int j) -> int {
      const int k = (j0 + j) * kKeys + kRowsPerWave * w + (l & 7);
      const int v = idx_row[min(k, p.topk - 1)];
      return k < p.topk ? v : -1;
    };
    auto issue_kv = [&](int stage, int vidx) {
      if (l < kRowsPerWave) s_mask[stage][kRowsPerWave * w + l] = vidx >= 0 ? 0.0f : -INFINITY;
      if (l < kRowChunks) {
        const uint32_t stage_base = __builtin_amdgcn_readfirstlane(
            lds_kv0 + static_cast<uint32_t>(stage * kLdsTileBytes + kRowsPerWave * w * kRow) + wave_half_pad);
#pragma unroll
        for (int r = 0; r < kRowsPerWave; ++r) {
          int id = __builtin_amdgcn_readlane(vidx, r);
          if constexpr (kDcpRemap) {
            if (id >= 0) {
              const int pos = id - dcp_kv_start;
              id = pos >= 0 ? ((pos & p.dcp_mask) * p.dcp_num_slots + dcp_slot_base + (pos >> p.dcp_shift)) : -1;
            }
          }
          const uint32_t dst = __builtin_amdgcn_readfirstlane(stage_base + static_cast<uint32_t>(r * kRow));
          if constexpr (kFast32) {
            const uint32_t id_u = static_cast<uint32_t>(id);
            const uint32_t soff = (id_u < kv_rows_u32) ? (id_u * static_cast<uint32_t>(kRow)) : kv_bytes_u32;
            asm volatile(
                "s_mov_b32 m0, %1\n\t"
                "buffer_load_dwordx4 %0, %2, %3 offen lds"
                :: "v"(voff_lane), "s"(dst), "s"(rsrc_kv32), "s"(soff)
                : "memory");
          } else {
            const bool ok = (id >= 0) && (static_cast<int64_t>(id) < p.kv_rows);
            const __amdgpu_buffer_rsrc_t rsrc_row = ok
                ? __builtin_amdgcn_make_buffer_rsrc(
                      const_cast<uint8_t*>(p.kv + static_cast<int64_t>(id) * kRow), 0, kRow, kBufferConfig)
                : rsrc_none;
            const uint32_t zero_s = 0u;
            asm volatile(
                "s_mov_b32 m0, %1\n\t"
                "buffer_load_dwordx4 %0, %2, %3 offen lds"
                :: "v"(voff_lane), "s"(dst), "s"(rsrc_row), "s"(zero_s)
                : "memory");
          }
        }
      }
    };

    int vq[kStages];
#pragma unroll
    for (int j = 0; j < kStages - 1; ++j)
      if (j < ntiles) issue_kv(j, load_idx(j));
#pragma unroll
    for (int r = 0; r < kStages; ++r)
      vq[r] = load_idx(kStages - 1 + r);

    for (int j = 0; j < ntiles; ++j) {
      const int stage = j % kStages;
      asm volatile("s_waitcnt vmcnt(1)" ::: "memory");
      lds_barrier();
      if (j + kStages - 1 < ntiles) issue_kv((j + kStages - 1) % kStages, vq[0]);
#pragma unroll
      for (int r = 0; r + 1 < kStages; ++r)
        vq[r] = vq[r + 1];
      vq[kStages - 1] = load_idx(j + 2 * kStages - 1);
      compute_tile(stage);
    }
  }

  const float l_tot = xsum16(xsum32(l_i));
  if constexpr (kSplit) {
    if (head_ok) {
      const int64_t ps = (static_cast<int64_t>(t) * gridDim.y + blockIdx.y) * p.H + n;
      float* ap = p.part_acc + ps * kDv + w * 128 + g * 4;
#pragma unroll
      for (int nb = 0; nb < 8; ++nb)
        *reinterpret_cast<floatx4*>(ap + nb * 16) = acc[nb];
      if (w == 0 && g == 0) {
        p.part_m[ps] = m_i;
        p.part_l[ps] = l_tot;
      }
    }
    if constexpr (!kFusedCombine) return;
    const uint32_t splits = static_cast<uint32_t>(gridDim.y);
    const int s_id = static_cast<int>(blockIdx.y);
    const int bslot = (splits <= 32u && (splits & (splits - 1u)) == 0u) ? __ffs(splits) : 0;
    uint32_t* arr = reinterpret_cast<uint32_t*>(p.barrier + static_cast<int64_t>(t) * 32 + bslot);
    __syncthreads();
    if (tid == 0) {
      const uint32_t prev = __hip_atomic_fetch_add(arr, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
      const uint32_t target = (prev / splits + 1u) * splits;
      while (static_cast<int32_t>(__hip_atomic_load(arr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) - target) < 0) {
      }
    }
    __syncthreads();
    // Each split CTA s_id combines head(s) h = s_id, s_id + splits, ... < p.H.
    // All 256 threads participate, each owning 2 output dims [2*tid, 2*tid+1].
    // After the ACQUIRE barrier above (which invalidates CU L1), regular loads
    // read the 2-4 MB partials straight out of the 256 MB L2 cache.
    const int d = tid * 2;
    const int isplits = static_cast<int>(splits);
    for (int h = s_id; h < p.H; h += isplits) {
      const int64_t base = static_cast<int64_t>(t) * isplits * p.H + h;
      float m = -INFINITY;
      for (int s = 0; s < isplits; ++s) {
        m = fmaxf(m, p.part_m[base + s * p.H]);
      }
      const float m_use = m == -INFINITY ? 0.0f : m;
      float l_acc = 0.0f;
      float o0 = 0.0f, o1 = 0.0f;
      for (int s = 0; s < isplits; ++s) {
        const int64_t ps = base + s * p.H;
        const float scale = __builtin_amdgcn_exp2f(p.part_m[ps] - m_use);
        l_acc += p.part_l[ps] * scale;
        const float2 v = *reinterpret_cast<const float2*>(p.part_acc + ps * kDv + d);
        o0 = fmaf(v.x, scale, o0);
        o1 = fmaf(v.y, scale, o1);
      }
      const float inv = l_acc > 0.0f ? 1.0f / l_acc : 0.0f;
      const bf16x2 r = {static_cast<__bf16>(o0 * inv), static_cast<__bf16>(o1 * inv)};
      *reinterpret_cast<bf16x2*>(p.out + (static_cast<int64_t>(t) * p.H + h) * kDv + d) = r;
      if (p.store_lse && tid == 0) {
        p.lse[static_cast<int64_t>(t) * p.H + h] =
            l_acc > 0.0f ? (m + log2f(l_acc)) * 0.6931471805599453f : -INFINITY;
      }
    }
    return;
  }
  if (!head_ok) return;
  const float inv = l_tot > 0.0f ? 1.0f / l_tot : 0.0f;
  __bf16* op = p.out + (static_cast<int64_t>(t) * p.H + n) * kDv + w * 128 + g * 4;
#pragma unroll
  for (int nb = 0; nb < 8; ++nb) {
    typedef __bf16 bf16x4 __attribute__((ext_vector_type(4)));
    const bf16x4 o = {
        static_cast<__bf16>(acc[nb][0] * inv),
        static_cast<__bf16>(acc[nb][1] * inv),
        static_cast<__bf16>(acc[nb][2] * inv),
        static_cast<__bf16>(acc[nb][3] * inv)};
    *reinterpret_cast<bf16x4*>(op + nb * 16) = o;
  }
  if (p.store_lse && w == 0 && g == 0)
    p.lse[static_cast<int64_t>(t) * p.H + n] = l_tot > 0.0f ? (m_i + log2f(l_tot)) * 0.6931471805599453f : -INFINITY;
}

// out[t, h] = bf16(sum_s acc_s 2^(m_s - M) / sum_s l_s 2^(m_s - M)), M = max_s m_s: one block
// per (row, head), thread i owning output dims [4i, 4i + 4), so the S partial loads of a head
// are two dependent round trips rather than 2H.
__global__ __launch_bounds__(128) void sparse_mla_split_combine_kernel(const Params p, int splits) {
  const int t = blockIdx.x / p.H;
  const int n = blockIdx.x - t * p.H;
  const int d = threadIdx.x * 4;
  const int64_t base = static_cast<int64_t>(t) * splits * p.H + n;
  float m = -INFINITY;
  for (int s = 0; s < splits; ++s)
    m = fmaxf(m, p.part_m[base + s * p.H]);
  const float m_use = m == -INFINITY ? 0.0f : m;
  float l = 0.0f;
  floatx4 o = {0, 0, 0, 0};
  for (int s = 0; s < splits; ++s) {
    const int64_t ps = base + s * p.H;
    const float scale = __builtin_amdgcn_exp2f(p.part_m[ps] - m_use);
    l += p.part_l[ps] * scale;
    o += *reinterpret_cast<const floatx4*>(p.part_acc + ps * kDv + d) * scale;
  }
  const float inv = l > 0.0f ? 1.0f / l : 0.0f;
  typedef __bf16 bf16x4 __attribute__((ext_vector_type(4)));
  const bf16x4 r = {
      static_cast<__bf16>(o[0] * inv),
      static_cast<__bf16>(o[1] * inv),
      static_cast<__bf16>(o[2] * inv),
      static_cast<__bf16>(o[3] * inv)};
  *reinterpret_cast<bf16x4*>(p.out + (static_cast<int64_t>(t) * p.H + n) * kDv + d) = r;
  if (p.store_lse && threadIdx.x == 0)
    p.lse[static_cast<int64_t>(t) * p.H + n] = l > 0.0f ? (m + log2f(l)) * 0.6931471805599453f : -INFINITY;
}

template <bool kDcpRemap = false, bool kFast32 = false, bool kUseFp8 = true>
inline bool fused_combine_resident_ok(int dev_id, int64_t total_blocks) {
  int ncu = 0;
  int bpsm = 0;
  if (hipDeviceGetAttribute(&ncu, hipDeviceAttributeMultiprocessorCount, dev_id) != hipSuccess || ncu <= 0) {
    return false;
  }
  if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
          &bpsm,
          reinterpret_cast<const void*>(sparse_mla_prefill_kernel<true, true, kDcpRemap, kFast32, kUseFp8>),
          kThreads,
          0) != hipSuccess ||
      bpsm <= 0) {
    return false;
  }
  return total_blocks <= static_cast<int64_t>(ncu) * static_cast<int64_t>(bpsm);
}

template <bool kDcpRemap, bool kFast32>
__global__ __launch_bounds__(64, 7) void sparse_mla_prefill_1w_kernel(const Params p) {
  // Zero-barrier 1-wave-per-query prefill kernel (64 threads/CTA, 252 regs, 0 spills,
  // 21,120 B LDS -> bpsm=7 = 7 waves/CU). Eliminates all cross-wave s_red LDS reductions
  // and s_barrier stalls (which cost ~21 ms/24L in the 4-wave kernel) and overlaps QK(0..15)
  // with DMA of keys 16..31 via s_waitcnt vmcnt(16).
  __shared__ __attribute__((aligned(16))) uint8_t s_kv[kLdsTileBytes];

  int t;
  {
    const int T = static_cast<int>(gridDim.x);
    const int q = T / kXcds;
    const int b = static_cast<int>(blockIdx.x);
    t = b < q * kXcds ? (b % kXcds) * q + b / kXcds : b;
  }
  const int l = threadIdx.x;
  const int n = l & 15;
  const int g = l >> 4;
  const bool head_ok = n < p.H;

  const int dcp_kv_start = kDcpRemap ? __builtin_amdgcn_readfirstlane(p.dcp_kv_start[t]) : 0;
  const int dcp_slot_base = kDcpRemap ? __builtin_amdgcn_readfirstlane(p.dcp_slot_base[t]) : 0;

  i32x8 qn_fp8[4];
  uint32_t scale_q[4];
  bf16x8 qr[2];
  const bf16x8 zero8 = {};
  {
    const i32x4 z4 = {0, 0, 0, 0};
    const int src0 = (((g >> 1) << 4) | n) << 2;
    const int src1 = (((2 + (g >> 1)) << 4) | n) << 2;
    const bool take_hi = (g & 1) != 0;
#pragma unroll
    for (int wg = 0; wg < 4; ++wg) {
      const __bf16* qnp = p.q_nope + t * p.sqn_t + n * p.sqn_h + wg * 128 + g * 32;
      i32x4 x0 = z4, x1 = z4, x2 = z4, x3 = z4;
      if (head_ok) {
        const i32x4* src = reinterpret_cast<const i32x4*>(qnp);
        x0 = src[0];
        x1 = src[1];
        x2 = src[2];
        x3 = src[3];
      }
      i32x8 q_raw;
      quant32_bf16_to_mxfp8(x0, x1, x2, x3, q_raw, scale_q[wg]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int lo0 = __builtin_amdgcn_ds_bpermute(src0, q_raw[i]);
        const int hi0 = __builtin_amdgcn_ds_bpermute(src0, q_raw[4 + i]);
        qn_fp8[wg][i] = take_hi ? hi0 : lo0;
        const int lo1 = __builtin_amdgcn_ds_bpermute(src1, q_raw[i]);
        const int hi1 = __builtin_amdgcn_ds_bpermute(src1, q_raw[4 + i]);
        qn_fp8[wg][4 + i] = take_hi ? hi1 : lo1;
      }
    }
    qr[0] = head_ok ? *reinterpret_cast<const bf16x8*>(p.q_rope + t * p.sqr_t + n * p.sqr_h + g * 8) : zero8;
    qr[1] = head_ok ? *reinterpret_cast<const bf16x8*>(p.q_rope + t * p.sqr_t + n * p.sqr_h + 32 + g * 8) : zero8;
  }

  const uint32_t kv_bytes_u32 = kFast32 ? static_cast<uint32_t>(p.kv_rows * kRow) : 0u;
  const uint32_t kv_rows_u32 = kFast32 ? static_cast<uint32_t>(p.kv_rows) : 0u;
  const __amdgpu_buffer_rsrc_t rsrc_kv32 =
      __builtin_amdgcn_make_buffer_rsrc(const_cast<uint8_t*>(p.kv), 0, kv_bytes_u32, kBufferConfig);
  const __amdgpu_buffer_rsrc_t rsrc_none =
      __builtin_amdgcn_make_buffer_rsrc(const_cast<uint8_t*>(p.kv), 0, 0, kBufferConfig);
  const uint32_t lds_kv0 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&s_kv[0]));
  const uint32_t voff_lane = static_cast<uint32_t>(l * 16);

  float m_i = -INFINITY;
  float l_i = 0.0f;
  floatx4 acc[32];
#pragma unroll
  for (int i = 0; i < 32; ++i)
    acc[i] = floatx4{0, 0, 0, 0};

  const int v_j = n >> 1;
  const int v_key = v_j < 4 ? g * 4 + v_j : 16 + g * 4 + (v_j - 4);
  const int v_off_base = v_key * kRow + (v_key >= 16 ? kHalfPad : 0) + (n & 1) * 8;
  const int32_t* idx_row = p.idx + static_cast<int64_t>(t) * p.topk;
  const int ntiles = (p.topk + kKeys - 1) / kKeys;

  auto fetch_id = [&](int tile_j) -> int {
    const int k = tile_j * kKeys + (l & 31);
    int v = (tile_j < ntiles && k < p.topk) ? idx_row[k] : -1;
    if constexpr (kDcpRemap) {
      if (v >= 0) {
        const int pos = v - dcp_kv_start;
        v = (pos >= 0) ? ((pos & p.dcp_mask) * p.dcp_num_slots + dcp_slot_base + (pos >> p.dcp_shift)) : INT_MAX;
      }
    }
    return v;
  };

  auto dma_row = [&](int id, uint32_t dst) {
    if constexpr (kFast32) {
      const uint32_t id_u = static_cast<uint32_t>(id);
      const uint32_t soff = (id_u < kv_rows_u32) ? (id_u * static_cast<uint32_t>(kRow)) : kv_bytes_u32;
      asm volatile(
          "s_mov_b32 m0, %1\n\t"
          "buffer_load_dwordx4 %0, %2, %3 offen lds"
          :: "v"(voff_lane), "s"(dst), "s"(rsrc_kv32), "s"(soff)
          : "memory");
    } else {
      const bool ok = (id >= 0) && (static_cast<int64_t>(id) < p.kv_rows);
      const __amdgpu_buffer_rsrc_t rsrc_row = ok
          ? __builtin_amdgcn_make_buffer_rsrc(
                const_cast<uint8_t*>(p.kv + static_cast<int64_t>(id) * kRow), 0, kRow, kBufferConfig)
          : rsrc_none;
      const uint32_t zero_s = 0u;
      asm volatile(
          "s_mov_b32 m0, %1\n\t"
          "buffer_load_dwordx4 %0, %2, %3 offen lds"
          :: "v"(voff_lane), "s"(dst), "s"(rsrc_row), "s"(zero_s)
          : "memory");
    }
  };

  int cur_id = fetch_id(0);

  for (int j = 0; j < ntiles; ++j) {
    const int id_lane = cur_id;
    const int nxt_id = fetch_id(j + 1);
    const uint32_t vmask32 = static_cast<uint32_t>(__builtin_amdgcn_ballot_w64(id_lane >= 0));
    if (vmask32 == 0u) {
      cur_id = nxt_id;
      continue;
    }

    if (l < kRowChunks) {
      const uint32_t base0 = __builtin_amdgcn_readfirstlane(lds_kv0);
#pragma unroll
      for (int r = 0; r < 16; ++r) {
        dma_row(
            __builtin_amdgcn_readlane(id_lane, r),
            __builtin_amdgcn_readfirstlane(base0 + static_cast<uint32_t>(r * kRow)));
      }
      const uint32_t base1 = __builtin_amdgcn_readfirstlane(base0 + static_cast<uint32_t>(16 * kRow + kHalfPad));
#pragma unroll
      for (int r = 0; r < 16; ++r) {
        dma_row(
            __builtin_amdgcn_readlane(id_lane, 16 + r),
            __builtin_amdgcn_readfirstlane(base1 + static_cast<uint32_t>(r * kRow)));
      }
    }

    const uint8_t* kvs = s_kv;
    floatx4 s0 = {0, 0, 0, 0}, s1 = {0, 0, 0, 0};

    // Half-tile QK overlap: compute keys 0..15 as soon as first 16 DMAs land (vmcnt(16)),
    // hiding keys 16..31 DMA latency while keeping regs <= 252 (bpsm = 7).
    asm volatile("s_waitcnt vmcnt(16)" ::: "memory");
    const uint8_t* kh = kvs;
    for (int h = 0; h < 2; ++h) {
      if (h == 1) {
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        kh = kvs + 16 * kRow + kHalfPad;
      }
      floatx4 sh = {0, 0, 0, 0};
#pragma unroll
      for (int wg = 0; wg < 4; ++wg) {
        const uint8_t* rh = kh + n * kRow + wg * 128 + g * 16;
        const i32x4 a0 = *reinterpret_cast<const i32x4*>(rh);
        const i32x4 a1 = *reinterpret_cast<const i32x4*>(rh + 64);
        floatx4 ch = mfma_fp8_scale(
            __builtin_shufflevector(a0, a1, 0, 1, 2, 3, 4, 5, 6, 7), qn_fp8[wg], floatx4{0, 0, 0, 0}, 127u, scale_q[wg]);
#pragma unroll
        for (int i = 0; i < 4; ++i)
          sh[i] = fmaf(ch[i], *reinterpret_cast<const float*>(kh + (g * 4 + i) * kRow + kScaleOff + 4 * wg), sh[i]);
      }
      const uint8_t* rph = kh + n * kRow + kRopeOff + g * 16;
      sh = mfma(*reinterpret_cast<const bf16x8*>(rph), qr[0], sh);
      sh = mfma(*reinterpret_cast<const bf16x8*>(rph + 64), qr[1], sh);
      if (h == 0)
        s0 = sh;
      else
        s1 = sh;
    }

    float sv[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      sv[i] = ((vmask32 >> (g * 4 + i)) & 1u) ? (s0[i] * p.qk_scale) : -INFINITY;
      sv[4 + i] = ((vmask32 >> (16 + g * 4 + i)) & 1u) ? (s1[i] * p.qk_scale) : -INFINITY;
    }
    float mloc =
        fmaxf(fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[2], sv[3])), fmaxf(fmaxf(sv[4], sv[5]), fmaxf(sv[6], sv[7])));
    mloc = xmax16(xmax32(mloc));
    if (__builtin_amdgcn_ballot_w64(mloc > m_i + 8.0f) != 0) {
      const float m_new = fmaxf(m_i, mloc);
      const float alpha = __builtin_amdgcn_exp2f(m_i - (m_new == -INFINITY ? 0.0f : m_new));
      l_i *= alpha;
#pragma unroll
      for (int nb = 0; nb < 32; ++nb)
        acc[nb] *= alpha;
      m_i = m_new;
    }
    const float m_use = m_i == -INFINITY ? 0.0f : m_i;
    float pv_p[8];
    float psum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      pv_p[i] = __builtin_amdgcn_exp2f(sv[i] - m_use);
      pv_p[4 + i] = __builtin_amdgcn_exp2f(sv[4 + i] - m_use);
      psum += pv_p[i] + pv_p[4 + i];
    }
    l_i += psum;

#pragma unroll
    for (int wg = 0; wg < 4; ++wg) {
      bf16x8 pb;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        pb[i] = static_cast<__bf16>(pv_p[i] * *reinterpret_cast<const float*>(kvs + (g * 4 + i) * kRow + kScaleOff + 4 * wg));
        pb[4 + i] = static_cast<__bf16>(
            pv_p[4 + i] * *reinterpret_cast<const float*>(kvs + (16 + g * 4 + i) * kRow + kHalfPad + kScaleOff + 4 * wg));
      }
      const int v_off = v_off_base + wg * 128;
      intx2 v_cur = __builtin_amdgcn_ds_read_tr8_b64_v2i32((lds_intx2*)(kvs + v_off));
#pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        intx2 v_nxt;
        if (nb + 1 < 8)
          v_nxt = __builtin_amdgcn_ds_read_tr8_b64_v2i32((lds_intx2*)(kvs + v_off + (nb + 1) * 16));
        acc[wg * 8 + nb] = mfma(cvt_fp8x8(v_cur), pb, acc[wg * 8 + nb]);
        if (nb + 1 < 8) v_cur = v_nxt;
      }
    }
    cur_id = nxt_id;
  }

  const float l_tot = xsum16(xsum32(l_i));
  const float inv_l = l_tot > 0.0f ? 1.0f / l_tot : 0.0f;
  if (head_ok) {
    __bf16* op = p.out + (static_cast<int64_t>(t) * p.H + n) * kDv + g * 4;
#pragma unroll
    for (int nb = 0; nb < 32; ++nb) {
      const floatx4 v = acc[nb] * inv_l;
      op[nb * 16 + 0] = static_cast<__bf16>(v[0]);
      op[nb * 16 + 1] = static_cast<__bf16>(v[1]);
      op[nb * 16 + 2] = static_cast<__bf16>(v[2]);
      op[nb * 16 + 3] = static_cast<__bf16>(v[3]);
    }
    if (p.store_lse && g == 0) {
      constexpr float kLn2 = 0.69314718055994530942f;
      p.lse[static_cast<int64_t>(t) * p.H + n] = l_tot > 0.0f ? (m_i + __builtin_amdgcn_logf(l_tot)) * kLn2 : -INFINITY;
    }
  }
}

template <bool kSplit, bool kFusedCombine, bool kDcpRemap>
inline void launch_prefill_dispatch(dim3 grid, DLDevice dev, const Params& p, bool fast32, int64_t use_fp8_mode) {
  using namespace host;
  const bool use_fp8 = (use_fp8_mode & 1) != 0;
  const bool use_1w = (!kSplit) && use_fp8 && ((use_fp8_mode & 2) != 0) && (grid.x >= 1024);
  if constexpr (!kSplit) {
    if (use_1w) {
      if (fast32) {
        LaunchKernel(grid, 64, dev)(sparse_mla_prefill_1w_kernel<kDcpRemap, true>, p);
      } else {
        LaunchKernel(grid, 64, dev)(sparse_mla_prefill_1w_kernel<kDcpRemap, false>, p);
      }
      return;
    }
  }
  if (use_fp8) {
    if (fast32) {
      LaunchKernel(grid, kThreads, dev)(sparse_mla_prefill_kernel<kSplit, kFusedCombine, kDcpRemap, true, true>, p);
    } else {
      LaunchKernel(grid, kThreads, dev)(sparse_mla_prefill_kernel<kSplit, kFusedCombine, kDcpRemap, false, true>, p);
    }
  } else {
    if (fast32) {
      LaunchKernel(grid, kThreads, dev)(sparse_mla_prefill_kernel<kSplit, kFusedCombine, kDcpRemap, true, false>, p);
    } else {
      LaunchKernel(grid, kThreads, dev)(sparse_mla_prefill_kernel<kSplit, kFusedCombine, kDcpRemap, false, false>, p);
    }
  }
}

template <bool kDcpRemap>
inline void launch_split_fused_dispatch(
    int64_t T, int64_t H, int64_t splits, DLDevice dev, const Params& p, bool fast32, bool use_fp8) {
  using namespace host;
  if (splits == 1) {
    launch_prefill_dispatch<false, false, kDcpRemap>(dim3(static_cast<uint32_t>(T)), dev, p, fast32, use_fp8);
    return;
  }
  const bool ok = use_fp8 ? (fast32 ? fused_combine_resident_ok<kDcpRemap, true, true>(dev.device_id, T * splits)
                                    : fused_combine_resident_ok<kDcpRemap, false, true>(dev.device_id, T * splits))
                          : (fast32 ? fused_combine_resident_ok<kDcpRemap, true, false>(dev.device_id, T * splits)
                                    : fused_combine_resident_ok<kDcpRemap, false, false>(dev.device_id, T * splits));
  const dim3 grid(static_cast<uint32_t>(T), static_cast<uint32_t>(splits));
  if (ok) {
    launch_prefill_dispatch<true, true, kDcpRemap>(grid, dev, p, fast32, use_fp8);
  } else {
    launch_prefill_dispatch<true, false, kDcpRemap>(grid, dev, p, fast32, use_fp8);
    LaunchKernel(static_cast<uint32_t>(T * H), 128, dev)(sparse_mla_split_combine_kernel, p, static_cast<int>(splits));
  }
}

}  // namespace sparse_mla_prefill_gfx950

struct SparseMlaPrefillGfx950Kernel {
  static void
  run(const tvm::ffi::TensorView q_nope,   // [T, H, 512] bf16, unit inner stride
      const tvm::ffi::TensorView q_rope,   // [T, H, 64] bf16, unit inner stride
      const tvm::ffi::TensorView kv,       // [N, 656] uint8 fp8_ds_mla rows
      const tvm::ffi::TensorView indices,  // [T, topk] int32, -1 = no key
      const tvm::ffi::TensorView out,      // [T, H, 512] bf16
      const tvm::ffi::TensorView lse,      // [T, H] fp32, natural log
      const double sm_scale,
      const int64_t store_lse,
      const int64_t use_fp8) {
    using namespace host;
    namespace k = sparse_mla_prefill_gfx950;
    const int64_t T = q_nope.size(0);
    const int64_t H = q_nope.size(1);
    RuntimeCheck(H >= 1 && H <= 16, "1..16 heads");
    RuntimeCheck(q_nope.size(2) == 512 && q_nope.stride(2) == 1, "q_nope [T, H, 512]");
    RuntimeCheck(q_rope.size(2) == 64 && q_rope.stride(2) == 1, "q_rope [T, H, 64]");
    RuntimeCheck(
        q_nope.stride(0) % 8 == 0 && q_nope.stride(1) % 8 == 0 && q_rope.stride(0) % 8 == 0 &&
            q_rope.stride(1) % 8 == 0,
        "q strides must keep 16-B alignment");
    RuntimeCheck(kv.size(-1) == k::kRow && kv.stride(0) == k::kRow, "kv [N, 656] bytes");
    RuntimeCheck(indices.size(0) == T && indices.stride(1) == 1 && indices.stride(0) == indices.size(1), "indices");
    // the index prefetch reads idx_row[topk - 1] before the tile loop
    RuntimeCheck(indices.size(1) >= 1, "topk must be at least 1");
    RuntimeCheck(out.stride(1) == 512 && out.stride(0) == H * 512 && lse.stride(0) == H, "out / lse dense");
    if (T == 0) return;
    k::Params p{};
    p.q_nope = static_cast<const __bf16*>(q_nope.data_ptr());
    p.q_rope = static_cast<const __bf16*>(q_rope.data_ptr());
    p.kv = static_cast<const uint8_t*>(kv.data_ptr());
    p.idx = static_cast<const int32_t*>(indices.data_ptr());
    p.kv_rows = kv.size(0);
    p.out = static_cast<__bf16*>(out.data_ptr());
    p.lse = static_cast<float*>(lse.data_ptr());
    p.sqn_t = q_nope.stride(0);
    p.sqn_h = q_nope.stride(1);
    p.sqr_t = q_rope.stride(0);
    p.sqr_h = q_rope.stride(1);
    p.H = static_cast<int>(H);
    p.topk = static_cast<int>(indices.size(1));
    p.qk_scale = static_cast<float>(sm_scale * 1.4426950408889634);
    p.store_lse = static_cast<int>(store_lse);
    k::launch_prefill_dispatch<false, false, false>(
        dim3(static_cast<uint32_t>(T)), q_nope.device(), p, p.kv_rows <= k::kMaxFast32Rows, use_fp8);
  }

  // The same attention with each row's key tiles split over `splits` CTAs, then combined
  // through part_acc [T, splits, H, 512] / part_ml [2, T, splits, H] fp32 workspaces.
  static void run_split(
      const tvm::ffi::TensorView q_nope,
      const tvm::ffi::TensorView q_rope,
      const tvm::ffi::TensorView kv,
      const tvm::ffi::TensorView indices,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView lse,
      const tvm::ffi::TensorView part_acc,
      const tvm::ffi::TensorView part_ml,
      const double sm_scale,
      const int64_t store_lse,
      const int64_t splits,
      const int64_t use_fp8) {
    using namespace host;
    namespace k = sparse_mla_prefill_gfx950;
    const int64_t T = q_nope.size(0);
    const int64_t H = q_nope.size(1);
    RuntimeCheck(H >= 1 && H <= 16, "1..16 heads");
    RuntimeCheck(q_nope.size(2) == 512 && q_nope.stride(2) == 1, "q_nope [T, H, 512]");
    RuntimeCheck(q_rope.size(2) == 64 && q_rope.stride(2) == 1, "q_rope [T, H, 64]");
    RuntimeCheck(
        q_nope.stride(0) % 8 == 0 && q_nope.stride(1) % 8 == 0 && q_rope.stride(0) % 8 == 0 &&
            q_rope.stride(1) % 8 == 0,
        "q strides must keep 16-B alignment");
    RuntimeCheck(kv.size(-1) == k::kRow && kv.stride(0) == k::kRow, "kv [N, 656] bytes");
    RuntimeCheck(indices.size(0) == T && indices.stride(1) == 1 && indices.stride(0) == indices.size(1), "indices");
    RuntimeCheck(indices.size(1) >= 1, "topk must be at least 1");
    RuntimeCheck(out.stride(1) == 512 && out.stride(0) == H * 512 && lse.stride(0) == H, "out / lse dense");
    RuntimeCheck(splits >= 1, "at least one split");
    RuntimeCheck(part_acc.numel() >= T * splits * H * 512 && part_ml.numel() >= 2 * T * splits * H, "workspace");
    if (T == 0) return;
    k::Params p{};
    p.q_nope = static_cast<const __bf16*>(q_nope.data_ptr());
    p.q_rope = static_cast<const __bf16*>(q_rope.data_ptr());
    p.kv = static_cast<const uint8_t*>(kv.data_ptr());
    p.idx = static_cast<const int32_t*>(indices.data_ptr());
    p.kv_rows = kv.size(0);
    p.out = static_cast<__bf16*>(out.data_ptr());
    p.lse = static_cast<float*>(lse.data_ptr());
    p.sqn_t = q_nope.stride(0);
    p.sqn_h = q_nope.stride(1);
    p.sqr_t = q_rope.stride(0);
    p.sqr_h = q_rope.stride(1);
    p.H = static_cast<int>(H);
    p.topk = static_cast<int>(indices.size(1));
    p.qk_scale = static_cast<float>(sm_scale * 1.4426950408889634);
    p.store_lse = static_cast<int>(store_lse);
    const int ntiles = (p.topk + k::kKeys - 1) / k::kKeys;
    p.tiles_per_split = (ntiles + static_cast<int>(splits) - 1) / static_cast<int>(splits);
    p.part_acc = static_cast<float*>(part_acc.data_ptr());
    p.part_m = static_cast<float*>(part_ml.data_ptr());
    p.part_l = p.part_m + T * splits * H;
    const DLDevice dev = q_nope.device();
    k::launch_prefill_dispatch<true, false, false>(
        dim3(static_cast<uint32_t>(T), static_cast<uint32_t>(splits)),
        dev,
        p,
        p.kv_rows <= k::kMaxFast32Rows,
        use_fp8 != 0);
    LaunchKernel(static_cast<uint32_t>(T * H), 128, dev)(
        k::sparse_mla_split_combine_kernel, p, static_cast<int>(splits));
  }

  // Single-launch cooperative-combine split-KV attention when all T * splits CTAs
  // are co-resident on the GPU; falls back seamlessly to the 2-launch path otherwise.
  static void run_split_fused(
      const tvm::ffi::TensorView q_nope,
      const tvm::ffi::TensorView q_rope,
      const tvm::ffi::TensorView kv,
      const tvm::ffi::TensorView indices,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView lse,
      const tvm::ffi::TensorView part_acc,
      const tvm::ffi::TensorView part_ml,
      const tvm::ffi::TensorView barrier,
      const double sm_scale,
      const int64_t store_lse,
      const int64_t splits,
      const int64_t use_fp8) {
    using namespace host;
    namespace k = sparse_mla_prefill_gfx950;
    const int64_t T = q_nope.size(0);
    const int64_t H = q_nope.size(1);
    RuntimeCheck(H >= 1 && H <= 16, "1..16 heads");
    RuntimeCheck(q_nope.size(2) == 512 && q_nope.stride(2) == 1, "q_nope [T, H, 512]");
    RuntimeCheck(q_rope.size(2) == 64 && q_rope.stride(2) == 1, "q_rope [T, H, 64]");
    RuntimeCheck(
        q_nope.stride(0) % 8 == 0 && q_nope.stride(1) % 8 == 0 && q_rope.stride(0) % 8 == 0 &&
            q_rope.stride(1) % 8 == 0,
        "q strides must keep 16-B alignment");
    RuntimeCheck(kv.size(-1) == k::kRow && kv.stride(0) == k::kRow, "kv [N, 656] bytes");
    RuntimeCheck(indices.size(0) == T && indices.stride(1) == 1 && indices.stride(0) == indices.size(1), "indices");
    RuntimeCheck(indices.size(1) >= 1, "topk must be at least 1");
    RuntimeCheck(out.stride(1) == 512 && out.stride(0) == H * 512 && lse.stride(0) == H, "out / lse dense");
    RuntimeCheck(splits >= 1, "at least one split");
    RuntimeCheck(part_acc.numel() >= T * splits * H * 512 && part_ml.numel() >= 2 * T * splits * H, "workspace");
    RuntimeCheck(barrier.numel() >= T * 32, "barrier workspace");
    if (T == 0) return;
    k::Params p{};
    p.q_nope = static_cast<const __bf16*>(q_nope.data_ptr());
    p.q_rope = static_cast<const __bf16*>(q_rope.data_ptr());
    p.kv = static_cast<const uint8_t*>(kv.data_ptr());
    p.idx = static_cast<const int32_t*>(indices.data_ptr());
    p.kv_rows = kv.size(0);
    p.out = static_cast<__bf16*>(out.data_ptr());
    p.lse = static_cast<float*>(lse.data_ptr());
    p.sqn_t = q_nope.stride(0);
    p.sqn_h = q_nope.stride(1);
    p.sqr_t = q_rope.stride(0);
    p.sqr_h = q_rope.stride(1);
    p.H = static_cast<int>(H);
    p.topk = static_cast<int>(indices.size(1));
    p.qk_scale = static_cast<float>(sm_scale * 1.4426950408889634);
    p.store_lse = static_cast<int>(store_lse);
    const int ntiles = (p.topk + k::kKeys - 1) / k::kKeys;
    p.tiles_per_split = (ntiles + static_cast<int>(splits) - 1) / static_cast<int>(splits);
    p.part_acc = static_cast<float*>(part_acc.data_ptr());
    p.part_m = static_cast<float*>(part_ml.data_ptr());
    p.part_l = p.part_m + T * splits * H;
    p.barrier = static_cast<int32_t*>(barrier.data_ptr());
    k::launch_split_fused_dispatch<false>(
        T, H, splits, q_nope.device(), p, p.kv_rows <= k::kMaxFast32Rows, use_fp8 != 0);
  }

  static void run_dcp_remap(
      const tvm::ffi::TensorView q_nope,
      const tvm::ffi::TensorView q_rope,
      const tvm::ffi::TensorView kv,
      const tvm::ffi::TensorView indices,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView lse,
      const tvm::ffi::TensorView dcp_kv_start,
      const tvm::ffi::TensorView dcp_slot_base,
      const double sm_scale,
      const int64_t store_lse,
      const int64_t dcp_mask,
      const int64_t dcp_shift,
      const int64_t dcp_num_slots,
      const int64_t use_fp8) {
    using namespace host;
    namespace k = sparse_mla_prefill_gfx950;
    const int64_t T = q_nope.size(0);
    const int64_t H = q_nope.size(1);
    RuntimeCheck(H >= 1 && H <= 16, "1..16 heads");
    RuntimeCheck(q_nope.size(2) == 512 && q_nope.stride(2) == 1, "q_nope [T, H, 512]");
    RuntimeCheck(q_rope.size(2) == 64 && q_rope.stride(2) == 1, "q_rope [T, H, 64]");
    RuntimeCheck(
        q_nope.stride(0) % 8 == 0 && q_nope.stride(1) % 8 == 0 && q_rope.stride(0) % 8 == 0 &&
            q_rope.stride(1) % 8 == 0,
        "q strides must keep 16-B alignment");
    RuntimeCheck(kv.size(-1) == k::kRow && kv.stride(0) == k::kRow, "kv [N, 656] bytes");
    RuntimeCheck(indices.size(0) == T && indices.stride(1) == 1 && indices.stride(0) == indices.size(1), "indices");
    RuntimeCheck(indices.size(1) >= 1, "topk must be at least 1");
    RuntimeCheck(out.stride(1) == 512 && out.stride(0) == H * 512 && lse.stride(0) == H, "out / lse dense");
    RuntimeCheck(
        dcp_kv_start.size(0) >= T && dcp_slot_base.size(0) >= T && dcp_kv_start.is_contiguous() &&
            dcp_slot_base.is_contiguous(),
        "dcp remap tables [T] int32");
    if (T == 0) return;
    k::Params p{};
    p.q_nope = static_cast<const __bf16*>(q_nope.data_ptr());
    p.q_rope = static_cast<const __bf16*>(q_rope.data_ptr());
    p.kv = static_cast<const uint8_t*>(kv.data_ptr());
    p.idx = static_cast<const int32_t*>(indices.data_ptr());
    p.kv_rows = kv.size(0);
    p.out = static_cast<__bf16*>(out.data_ptr());
    p.lse = static_cast<float*>(lse.data_ptr());
    p.sqn_t = q_nope.stride(0);
    p.sqn_h = q_nope.stride(1);
    p.sqr_t = q_rope.stride(0);
    p.sqr_h = q_rope.stride(1);
    p.H = static_cast<int>(H);
    p.topk = static_cast<int>(indices.size(1));
    p.qk_scale = static_cast<float>(sm_scale * 1.4426950408889634);
    p.store_lse = static_cast<int>(store_lse);
    p.dcp_kv_start = static_cast<const int32_t*>(dcp_kv_start.data_ptr());
    p.dcp_slot_base = static_cast<const int32_t*>(dcp_slot_base.data_ptr());
    p.dcp_mask = static_cast<int>(dcp_mask);
    p.dcp_shift = static_cast<int>(dcp_shift);
    p.dcp_num_slots = static_cast<int>(dcp_num_slots);
    k::launch_prefill_dispatch<false, false, true>(
        dim3(static_cast<uint32_t>(T)), q_nope.device(), p, p.kv_rows <= k::kMaxFast32Rows, use_fp8);
  }

  static void run_split_dcp_remap(
      const tvm::ffi::TensorView q_nope,
      const tvm::ffi::TensorView q_rope,
      const tvm::ffi::TensorView kv,
      const tvm::ffi::TensorView indices,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView lse,
      const tvm::ffi::TensorView part_acc,
      const tvm::ffi::TensorView part_ml,
      const tvm::ffi::TensorView dcp_kv_start,
      const tvm::ffi::TensorView dcp_slot_base,
      const double sm_scale,
      const int64_t store_lse,
      const int64_t splits,
      const int64_t dcp_mask,
      const int64_t dcp_shift,
      const int64_t dcp_num_slots,
      const int64_t use_fp8) {
    using namespace host;
    namespace k = sparse_mla_prefill_gfx950;
    const int64_t T = q_nope.size(0);
    const int64_t H = q_nope.size(1);
    RuntimeCheck(H >= 1 && H <= 16, "1..16 heads");
    RuntimeCheck(q_nope.size(2) == 512 && q_nope.stride(2) == 1, "q_nope [T, H, 512]");
    RuntimeCheck(q_rope.size(2) == 64 && q_rope.stride(2) == 1, "q_rope [T, H, 64]");
    RuntimeCheck(
        q_nope.stride(0) % 8 == 0 && q_nope.stride(1) % 8 == 0 && q_rope.stride(0) % 8 == 0 &&
            q_rope.stride(1) % 8 == 0,
        "q strides must keep 16-B alignment");
    RuntimeCheck(kv.size(-1) == k::kRow && kv.stride(0) == k::kRow, "kv [N, 656] bytes");
    RuntimeCheck(indices.size(0) == T && indices.stride(1) == 1 && indices.stride(0) == indices.size(1), "indices");
    RuntimeCheck(indices.size(1) >= 1, "topk must be at least 1");
    RuntimeCheck(out.stride(1) == 512 && out.stride(0) == H * 512 && lse.stride(0) == H, "out / lse dense");
    RuntimeCheck(splits >= 1, "at least one split");
    RuntimeCheck(part_acc.numel() >= T * splits * H * 512 && part_ml.numel() >= 2 * T * splits * H, "workspace");
    RuntimeCheck(
        dcp_kv_start.size(0) >= T && dcp_slot_base.size(0) >= T && dcp_kv_start.is_contiguous() &&
            dcp_slot_base.is_contiguous(),
        "dcp remap tables [T] int32");
    if (T == 0) return;
    k::Params p{};
    p.q_nope = static_cast<const __bf16*>(q_nope.data_ptr());
    p.q_rope = static_cast<const __bf16*>(q_rope.data_ptr());
    p.kv = static_cast<const uint8_t*>(kv.data_ptr());
    p.idx = static_cast<const int32_t*>(indices.data_ptr());
    p.kv_rows = kv.size(0);
    p.out = static_cast<__bf16*>(out.data_ptr());
    p.lse = static_cast<float*>(lse.data_ptr());
    p.sqn_t = q_nope.stride(0);
    p.sqn_h = q_nope.stride(1);
    p.sqr_t = q_rope.stride(0);
    p.sqr_h = q_rope.stride(1);
    p.H = static_cast<int>(H);
    p.topk = static_cast<int>(indices.size(1));
    p.qk_scale = static_cast<float>(sm_scale * 1.4426950408889634);
    p.store_lse = static_cast<int>(store_lse);
    const int ntiles = (p.topk + k::kKeys - 1) / k::kKeys;
    p.tiles_per_split = (ntiles + static_cast<int>(splits) - 1) / static_cast<int>(splits);
    p.part_acc = static_cast<float*>(part_acc.data_ptr());
    p.part_m = static_cast<float*>(part_ml.data_ptr());
    p.part_l = p.part_m + T * splits * H;
    p.dcp_kv_start = static_cast<const int32_t*>(dcp_kv_start.data_ptr());
    p.dcp_slot_base = static_cast<const int32_t*>(dcp_slot_base.data_ptr());
    p.dcp_mask = static_cast<int>(dcp_mask);
    p.dcp_shift = static_cast<int>(dcp_shift);
    p.dcp_num_slots = static_cast<int>(dcp_num_slots);
    const DLDevice dev = q_nope.device();
    k::launch_prefill_dispatch<true, false, true>(
        dim3(static_cast<uint32_t>(T), static_cast<uint32_t>(splits)),
        dev,
        p,
        p.kv_rows <= k::kMaxFast32Rows,
        use_fp8 != 0);
    LaunchKernel(static_cast<uint32_t>(T * H), 128, dev)(
        k::sparse_mla_split_combine_kernel, p, static_cast<int>(splits));
  }

  static void run_split_fused_dcp_remap(
      const tvm::ffi::TensorView q_nope,
      const tvm::ffi::TensorView q_rope,
      const tvm::ffi::TensorView kv,
      const tvm::ffi::TensorView indices,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView lse,
      const tvm::ffi::TensorView part_acc,
      const tvm::ffi::TensorView part_ml,
      const tvm::ffi::TensorView barrier,
      const tvm::ffi::TensorView dcp_kv_start,
      const tvm::ffi::TensorView dcp_slot_base,
      const double sm_scale,
      const int64_t store_lse,
      const int64_t splits,
      const int64_t dcp_mask,
      const int64_t dcp_shift,
      const int64_t dcp_num_slots,
      const int64_t use_fp8) {
    using namespace host;
    namespace k = sparse_mla_prefill_gfx950;
    const int64_t T = q_nope.size(0);
    const int64_t H = q_nope.size(1);
    RuntimeCheck(H >= 1 && H <= 16, "1..16 heads");
    RuntimeCheck(q_nope.size(2) == 512 && q_nope.stride(2) == 1, "q_nope [T, H, 512]");
    RuntimeCheck(q_rope.size(2) == 64 && q_rope.stride(2) == 1, "q_rope [T, H, 64]");
    RuntimeCheck(
        q_nope.stride(0) % 8 == 0 && q_nope.stride(1) % 8 == 0 && q_rope.stride(0) % 8 == 0 &&
            q_rope.stride(1) % 8 == 0,
        "q strides must keep 16-B alignment");
    RuntimeCheck(kv.size(-1) == k::kRow && kv.stride(0) == k::kRow, "kv [N, 656] bytes");
    RuntimeCheck(indices.size(0) == T && indices.stride(1) == 1 && indices.stride(0) == indices.size(1), "indices");
    RuntimeCheck(indices.size(1) >= 1, "topk must be at least 1");
    RuntimeCheck(out.stride(1) == 512 && out.stride(0) == H * 512 && lse.stride(0) == H, "out / lse dense");
    RuntimeCheck(splits >= 1, "at least one split");
    RuntimeCheck(part_acc.numel() >= T * splits * H * 512 && part_ml.numel() >= 2 * T * splits * H, "workspace");
    RuntimeCheck(barrier.numel() >= T * 32, "barrier workspace");
    RuntimeCheck(
        dcp_kv_start.size(0) >= T && dcp_slot_base.size(0) >= T && dcp_kv_start.is_contiguous() &&
            dcp_slot_base.is_contiguous(),
        "dcp remap tables [T] int32");
    if (T == 0) return;
    k::Params p{};
    p.q_nope = static_cast<const __bf16*>(q_nope.data_ptr());
    p.q_rope = static_cast<const __bf16*>(q_rope.data_ptr());
    p.kv = static_cast<const uint8_t*>(kv.data_ptr());
    p.idx = static_cast<const int32_t*>(indices.data_ptr());
    p.kv_rows = kv.size(0);
    p.out = static_cast<__bf16*>(out.data_ptr());
    p.lse = static_cast<float*>(lse.data_ptr());
    p.sqn_t = q_nope.stride(0);
    p.sqn_h = q_nope.stride(1);
    p.sqr_t = q_rope.stride(0);
    p.sqr_h = q_rope.stride(1);
    p.H = static_cast<int>(H);
    p.topk = static_cast<int>(indices.size(1));
    p.qk_scale = static_cast<float>(sm_scale * 1.4426950408889634);
    p.store_lse = static_cast<int>(store_lse);
    p.dcp_kv_start = static_cast<const int32_t*>(dcp_kv_start.data_ptr());
    p.dcp_slot_base = static_cast<const int32_t*>(dcp_slot_base.data_ptr());
    p.dcp_mask = static_cast<int>(dcp_mask);
    p.dcp_shift = static_cast<int>(dcp_shift);
    p.dcp_num_slots = static_cast<int>(dcp_num_slots);
    const int ntiles = (p.topk + k::kKeys - 1) / k::kKeys;
    p.tiles_per_split = (ntiles + static_cast<int>(splits) - 1) / static_cast<int>(splits);
    p.part_acc = static_cast<float*>(part_acc.data_ptr());
    p.part_m = static_cast<float*>(part_ml.data_ptr());
    p.part_l = p.part_m + T * splits * H;
    p.barrier = static_cast<int32_t*>(barrier.data_ptr());
    k::launch_split_fused_dispatch<true>(
        T, H, splits, q_nope.device(), p, p.kv_rows <= k::kMaxFast32Rows, use_fp8 != 0);
  }
};

}  // namespace sglang
