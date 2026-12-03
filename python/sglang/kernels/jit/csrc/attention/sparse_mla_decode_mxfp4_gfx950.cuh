// Native gfx950 DSA sparse MLA decode over 400-byte MXFP4 KV rows:
// [256 packed E2M1 NoPE bytes | 16 E8M0 scales | 64 BF16 RoPE values].
// One CTA per (row, split), 8 waves x 16 heads (1 <= H <= 128). Q NoPE is
// quantized on the fly to MXFP8 for scaled FP4xFP8 MFMA; RoPE and PV run in BF16.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstdint>

namespace sglang::sparse_mla_decode_mxfp4_gfx950 {

constexpr int kDv = 512;
constexpr int kDr = 64;
constexpr int kRow = 400;
constexpr int kScaleOff = 256;
constexpr int kRopeOff = 272;
constexpr int kRowChunks = 25;
constexpr int kKeys = 32;
constexpr int kWaves = 8;
constexpr int kThreads = 512;
constexpr int kRowsPerWave = 4;
constexpr int kStages = 2;
constexpr int kTileBytes = 12800;
constexpr int kSvPad = 16;
constexpr int kSvStride = 528;
constexpr int kBufferConfig = 0x00020000;
constexpr double kLog2e = 1.4426950408889634;
constexpr float kLn2 = 0.6931471805599453f;

static_assert(kRowChunks * 16 == kRow);
static_assert(kKeys * kRow == kTileBytes);
static_assert(kWaves * 64 == kThreads);
static_assert(kWaves * kRowsPerWave == kKeys);
static_assert(2 * kRowChunks <= 64);
static_assert(kDv + kSvPad == kSvStride);

struct Params {
  const __bf16* __restrict__ q_nope;
  const __bf16* __restrict__ q_rope;
  const uint8_t* __restrict__ kv;
  const int32_t* __restrict__ idx;
  const int32_t* __restrict__ topk_length;
  int64_t kv_rows;
  int64_t kv_stride_b;
  __bf16* __restrict__ out;
  float* __restrict__ lse;
  int64_t sqn_r;
  int64_t sqn_h;
  int64_t sqr_r;
  int64_t sqr_h;
  int H;
  int topk;
  float qk_scale;
  // kSplit workspaces: part_acc [R, S, H, 512], part_m/part_l [R, S, H] (log2 domain).
  float* __restrict__ part_acc;
  float* __restrict__ part_m;
  float* __restrict__ part_l;
};

#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx950__)
#error "sparse_mla_decode_mxfp4_gfx950.cuh requires gfx950"
#endif

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx950__)

using bf16x2 = __bf16 __attribute__((ext_vector_type(2)));
using bf16x4 = __bf16 __attribute__((ext_vector_type(4)));
using bf16x8 = __bf16 __attribute__((ext_vector_type(8)));
using floatx4 = float __attribute__((ext_vector_type(4)));
using i32x4 = int __attribute__((ext_vector_type(4)));
using i32x8 = int __attribute__((ext_vector_type(8)));
using uint32x2 = uint32_t __attribute__((ext_vector_type(2)));
using uint32x4 = uint32_t __attribute__((ext_vector_type(4)));
using lds_bf16x4 = __attribute__((address_space(3))) bf16x4;

SGL_DEVICE void lds_barrier() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();
}

SGL_DEVICE float xmax32(float x) {
  const uint32x2 r = __builtin_amdgcn_permlane32_swap(__float_as_uint(x), __float_as_uint(x), false, true);
  return fmaxf(__uint_as_float(r[0]), __uint_as_float(r[1]));
}

SGL_DEVICE float xmax16(float x) {
  const uint32x2 r = __builtin_amdgcn_permlane16_swap(__float_as_uint(x), __float_as_uint(x), false, true);
  return fmaxf(__uint_as_float(r[0]), __uint_as_float(r[1]));
}

SGL_DEVICE float xsum32(float x) {
  const uint32x2 r = __builtin_amdgcn_permlane32_swap(__float_as_uint(x), __float_as_uint(x), false, true);
  return __uint_as_float(r[0]) + __uint_as_float(r[1]);
}

SGL_DEVICE float xsum16(float x) {
  const uint32x2 r = __builtin_amdgcn_permlane16_swap(__float_as_uint(x), __float_as_uint(x), false, true);
  return __uint_as_float(r[0]) + __uint_as_float(r[1]);
}

SGL_DEVICE uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t r;
  asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(r) : "v"(lo), "v"(hi));
  return r;
}

SGL_DEVICE int pack_fp8_x4(float v0, float v1, float v2, float v3) {
  const int lo = __builtin_amdgcn_cvt_pk_fp8_f32(v0, v1, 0, false);
  return __builtin_amdgcn_cvt_pk_fp8_f32(v2, v3, lo, true);
}

SGL_DEVICE bf16x8 cvt_fp4(uint32_t word, float scale) {
  const bf16x2 a = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp4(word, scale, 0);
  const bf16x2 b = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp4(word, scale, 1);
  const bf16x2 c = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp4(word, scale, 2);
  const bf16x2 d = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp4(word, scale, 3);
  return bf16x8{a[0], a[1], b[0], b[1], c[0], c[1], d[0], d[1]};
}

SGL_DEVICE floatx4 mfma_bf16(bf16x8 a, bf16x8 b, floatx4 acc) {
  return __builtin_amdgcn_mfma_f32_16x16x32_bf16(a, b, acc, 0, 0, 0);
}

template <int Ks>
SGL_DEVICE floatx4 mfma_qk_nope(i32x4 k4, i32x8 q8, floatx4 acc, uint32_t sk, uint32_t sq) {
  const i32x8 k8 = __builtin_shufflevector(k4, k4, 0, 1, 2, 3, -1, -1, -1, -1);
  return __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(
      k8, q8, acc, 4, 0, 0, static_cast<int>(sk), Ks, static_cast<int>(sq));
}

SGL_DEVICE uint32_t q_e8m0(float amax) {
  const float ratio = fmaxf(amax, 1e-30f) * (1.0f / 448.0f);
  const uint32_t bits = __float_as_uint(ratio);
  const uint32_t e = (bits >> 23) + ((bits & 0x7fffffu) != 0);
  return e < 254u ? e : 254u;
}

SGL_DEVICE float q_inv_scale(uint32_t e) {
  return e < 254u ? __uint_as_float((254u - e) << 23) : 0.0f;
}

SGL_DEVICE uint32_t quant_half_block(bf16x8 h0, bf16x8 h1, i32x4& out) {
  float f[16];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    f[i] = static_cast<float>(h0[i]);
    f[8 + i] = static_cast<float>(h1[i]);
    amax = fmaxf(amax, fabsf(f[i]));
    amax = fmaxf(amax, fabsf(f[8 + i]));
  }
  // Each 32-channel MXFP8 block spans lane groups (g, g ^ 1).
  const uint32_t abits = __float_as_uint(amax);
  const uint32x2 sw = __builtin_amdgcn_permlane16_swap(abits, abits, false, true);
  amax = fmaxf(__uint_as_float(sw[0]), __uint_as_float(sw[1]));
  const uint32_t e = q_e8m0(amax);
  const float inv = q_inv_scale(e);
  out[0] = pack_fp8_x4(f[0] * inv, f[1] * inv, f[2] * inv, f[3] * inv);
  out[1] = pack_fp8_x4(f[4] * inv, f[5] * inv, f[6] * inv, f[7] * inv);
  out[2] = pack_fp8_x4(f[8] * inv, f[9] * inv, f[10] * inv, f[11] * inv);
  out[3] = pack_fp8_x4(f[12] * inv, f[13] * inv, f[14] * inv, f[15] * inv);
  return e;
}

// Loads BF16 RoPE and quantizes BF16 NoPE into MXFP8 for scaled 16x16x128 MFMA.
// Returns the packed 4-byte E8M0 scale word routed to lane group g's K-block.
SGL_DEVICE uint32_t load_fused_q(const Params& p, int r, int w, int m, int g, i32x8 qn[4], bf16x8 qr[2]) {
  const bf16x8 zero8 = {};
  const int head = 16 * w + m;
  const bool head_ok = head < p.H;
  const int safe_head = head_ok ? head : 0;
  const __bf16* qrp = p.q_rope + r * p.sqr_r + safe_head * p.sqr_h + 8 * g;
  qr[0] = head_ok ? *reinterpret_cast<const bf16x8*>(qrp) : zero8;
  qr[1] = head_ok ? *reinterpret_cast<const bf16x8*>(qrp + 32) : zero8;

  const __bf16* qnp = p.q_nope + r * p.sqn_r + safe_head * p.sqn_h + 16 * g;
  uint32_t pack_lo = 0u;
  uint32_t pack_hi = 0u;
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const __bf16* base = qnp + 128 * ks;
    const bf16x8 a0 = head_ok ? *reinterpret_cast<const bf16x8*>(base) : zero8;
    const bf16x8 a1 = head_ok ? *reinterpret_cast<const bf16x8*>(base + 8) : zero8;
    const bf16x8 b0 = head_ok ? *reinterpret_cast<const bf16x8*>(base + 64) : zero8;
    const bf16x8 b1 = head_ok ? *reinterpret_cast<const bf16x8*>(base + 72) : zero8;
    i32x4 lo, hi;
    const uint32_t e_lo = quant_half_block(a0, a1, lo);
    const uint32_t e_hi = quant_half_block(b0, b1, hi);
    qn[ks] = __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7);
    pack_lo |= e_lo << (8 * ks);
    pack_hi |= e_hi << (8 * ks);
  }
  // Route (g=0,1 -> block 0/2; g=2,3 -> block 1/3) so lane group g holds block g.
  const uint32x2 sw = __builtin_amdgcn_permlane32_swap(pack_lo, pack_hi, false, true);
  return sw[g & 1];
}

template <bool kSplit, bool kWideRows>
__global__ __launch_bounds__(kThreads, 2) void sparse_mla_decode_mxfp4_kernel(const Params p) {
  __shared__ __attribute__((aligned(16))) uint8_t s_kv[kStages][kTileBytes];
  __shared__ __attribute__((aligned(16))) float s_mask[kStages][kKeys];
  __shared__ __attribute__((aligned(16))) __bf16 s_v[kKeys][kSvStride];

  const int r = static_cast<int>(blockIdx.x);
  const int tid = threadIdx.x;
  const int w = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int l = tid & 63;
  const int m = l & 15;
  const int g = l >> 4;
  const bool active_wave = (16 * w < p.H);
  const int head = 16 * w + m;
  const bool head_ok = head < p.H;

  const int num_keys = (p.kv_rows == 0) ? 0 : min(max(p.topk_length[r], 0), p.topk);
  int kv_begin = 0;
  int kv_end = num_keys;
  if constexpr (kSplit) {
    const int total_tiles = (num_keys + kKeys - 1) / kKeys;
    const int splits = static_cast<int>(gridDim.y);
    const int split_id = static_cast<int>(blockIdx.y);
    const int tiles_per_split = (total_tiles + splits - 1) / splits;
    const int tile_begin = min(split_id * tiles_per_split, total_tiles);
    const int tile_end = min(tile_begin + tiles_per_split, total_tiles);
    kv_begin = tile_begin * kKeys;
    kv_end = min(tile_end * kKeys, num_keys);
  }
  const int ntiles = (kv_end > kv_begin) ? ((kv_end - kv_begin + kKeys - 1) / kKeys) : 0;
  const int32_t* idx_row = p.idx + static_cast<int64_t>(r) * p.topk;

  auto load_idx = [&](int j) -> int {
    const int k = kv_begin + j * kKeys + kRowsPerWave * w + (l & 3);
    return k < kv_end ? idx_row[k] : -1;
  };

  const uint32_t kv_span =
      (kWideRows || p.kv_rows == 0) ? 0u : static_cast<uint32_t>((p.kv_rows - 1) * p.kv_stride_b + kRow);
  const __amdgpu_buffer_rsrc_t rsrc_kv =
      __builtin_amdgcn_make_buffer_rsrc(const_cast<uint8_t*>(p.kv), 0, static_cast<int>(kv_span), kBufferConfig);
  const __amdgpu_buffer_rsrc_t rsrc_none =
      __builtin_amdgcn_make_buffer_rsrc(const_cast<uint8_t*>(p.kv), 0, 0, kBufferConfig);

  auto issue_kv = [&](int stage, int vidx) {
    if (l < kRowsPerWave) {
      s_mask[stage][kRowsPerWave * w + l] = (vidx >= 0 && static_cast<int64_t>(vidx) < p.kv_rows) ? 0.0f : -INFINITY;
    }
    if constexpr (kWideRows) {
      if (l < kRowChunks) {
#pragma unroll
        for (int row = 0; row < kRowsPerWave; ++row) {
          const int id = __builtin_amdgcn_readlane(vidx, row);
          auto* dst = (__attribute__((address_space(3))) void*)&s_kv[stage][(kRowsPerWave * w + row) * kRow];
          if (id >= 0 && static_cast<int64_t>(id) < p.kv_rows) {
            const __amdgpu_buffer_rsrc_t rsrc_row = __builtin_amdgcn_make_buffer_rsrc(
                const_cast<uint8_t*>(p.kv + static_cast<int64_t>(id) * p.kv_stride_b), 0, kRow, kBufferConfig);
            __builtin_amdgcn_raw_ptr_buffer_load_lds(rsrc_row, dst, 16, l * 16, 0, 0, 0);
          } else {
            __builtin_amdgcn_raw_ptr_buffer_load_lds(rsrc_none, dst, 16, 0, 0, 0, 0);
          }
        }
      }
    } else if (l < 2 * kRowChunks) {
      const uint32_t kv_rows_u32 = static_cast<uint32_t>(p.kv_rows);
      const uint32_t stride_u32 = static_cast<uint32_t>(p.kv_stride_b);
      const bool second = l >= kRowChunks;
      const int vec_off = (l - (second ? kRowChunks : 0)) * 16;
#pragma unroll
      for (int pair = 0; pair < kRowsPerWave / 2; ++pair) {
        const int id0 = __builtin_amdgcn_readlane(vidx, 2 * pair);
        const int id1 = __builtin_amdgcn_readlane(vidx, 2 * pair + 1);
        const int id = second ? id1 : id0;
        const uint32_t voff =
            static_cast<uint32_t>(id) < kv_rows_u32 ? static_cast<uint32_t>(id) * stride_u32 + vec_off : kv_span;
        auto* dst = (__attribute__((address_space(3))) void*)&s_kv[stage][(kRowsPerWave * w + 2 * pair) * kRow];
        __builtin_amdgcn_raw_ptr_buffer_load_lds(rsrc_kv, dst, 16, voff, 0, 0, 0);
      }
    }
  };

  // Prologue: issue tile 0 DMA, overlap Q load/quantize, prefetch tile 1 indices.
  if (ntiles > 0) issue_kv(0, load_idx(0));
  i32x8 qn[4];
  bf16x8 qr[2];
  uint32_t scale_q = 0u;
  if (ntiles > 0 && active_wave) {
    scale_q = load_fused_q(p, r, w, m, g, qn, qr);
  }
  int vnext = (1 < ntiles) ? load_idx(1) : -1;

  float m_i = -INFINITY;
  float l_i = 0.0f;
  floatx4 acc[32];
#pragma unroll
  for (int nb = 0; nb < 32; ++nb) {
    acc[nb] = floatx4{0.0f, 0.0f, 0.0f, 0.0f};
  }

  const int vk = kRowsPerWave * w + (l & 3);
  const int vblk = l >> 2;
  const int v_key0 = 4 * g + (m >> 2);
  const int v_col0 = 4 * (m & 3);

  for (int j = 0; j < ntiles; ++j) {
    const int stage = j & 1;
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    lds_barrier();
    if (j + 1 < ntiles) issue_kv(stage ^ 1, vnext);
    if (j + 2 < ntiles) vnext = load_idx(j + 2);

    const uint8_t* kvs = s_kv[stage];

    // All 8 waves dequantize 32 keys x 16 scale blocks into s_v (1 block per thread).
    {
      const uint32x4 raw = *reinterpret_cast<const uint32x4*>(kvs + vk * kRow + 16 * vblk);
      const float sc = __uint_as_float(static_cast<uint32_t>(kvs[vk * kRow + kScaleOff + vblk]) << 23);
      __bf16* dst = &s_v[vk][32 * vblk];
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        *reinterpret_cast<bf16x8*>(dst + 8 * d) = cvt_fp4(raw[d], sc);
      }
    }

    bf16x8 pb = {};
    if (active_wave) {
      const uint8_t* k_row0 = kvs + m * kRow;
      const uint8_t* k_row1 = k_row0 + 16 * kRow;
      floatx4 c0 = {0.0f, 0.0f, 0.0f, 0.0f};
      floatx4 c1 = {0.0f, 0.0f, 0.0f, 0.0f};
      auto qk_nope_step = [&]<int Ks>() {
        // FP4 MFMA src0 uses contiguous K = 32*g + 0..31 (16 bytes at 64*Ks + 16*g).
        const int off = 64 * Ks + 16 * g;
        const i32x4 k0 = *reinterpret_cast<const i32x4*>(k_row0 + off);
        const i32x4 k1 = *reinterpret_cast<const i32x4*>(k_row1 + off);
        const uint32_t sk0 = k_row0[kScaleOff + 4 * Ks + g];
        const uint32_t sk1 = k_row1[kScaleOff + 4 * Ks + g];
        c0 = mfma_qk_nope<Ks>(k0, qn[Ks], c0, sk0, scale_q);
        c1 = mfma_qk_nope<Ks>(k1, qn[Ks], c1, sk1, scale_q);
      };
      qk_nope_step.template operator()<0>();
      qk_nope_step.template operator()<1>();
      qk_nope_step.template operator()<2>();
      qk_nope_step.template operator()<3>();

      floatx4 c0_rope = {0.0f, 0.0f, 0.0f, 0.0f};
      floatx4 c1_rope = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int rks = 0; rks < 2; ++rks) {
        const int roff = kRopeOff + (32 * rks + 8 * g) * 2;
        const bf16x8 kr0 = *reinterpret_cast<const bf16x8*>(k_row0 + roff);
        const bf16x8 kr1 = *reinterpret_cast<const bf16x8*>(k_row1 + roff);
        c0_rope = mfma_bf16(kr0, qr[rks], c0_rope);
        c1_rope = mfma_bf16(kr1, qr[rks], c1_rope);
      }
      c0 += c0_rope;
      c1 += c1_rope;

      const floatx4 mk0 = *reinterpret_cast<const floatx4*>(&s_mask[stage][4 * g]);
      const floatx4 mk1 = *reinterpret_cast<const floatx4*>(&s_mask[stage][16 + 4 * g]);
      float sv[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        sv[i] = fmaf(c0[i], p.qk_scale, mk0[i]);
        sv[4 + i] = fmaf(c1[i], p.qk_scale, mk1[i]);
      }

      float mloc =
          fmaxf(fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[2], sv[3])), fmaxf(fmaxf(sv[4], sv[5]), fmaxf(sv[6], sv[7])));
      mloc = xmax16(xmax32(mloc));
      if (__builtin_amdgcn_ballot_w64(head_ok && (mloc > m_i + 8.0f)) != 0) {
        const float m_new = fmaxf(m_i, mloc);
        const float alpha = __builtin_amdgcn_exp2f(m_i - (m_new == -INFINITY ? 0.0f : m_new));
        l_i *= alpha;
#pragma unroll
        for (int nb = 0; nb < 32; ++nb) {
          acc[nb] *= alpha;
        }
        m_i = m_new;
      }

      const float m_use = (m_i == -INFINITY) ? 0.0f : m_i;
      float prob[8];
      float psum = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        prob[i] = __builtin_amdgcn_exp2f(sv[i] - m_use);
        prob[4 + i] = __builtin_amdgcn_exp2f(sv[4 + i] - m_use);
        psum += prob[i] + prob[4 + i];
      }
      l_i += psum;

      uint32_t pb_u32[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        pb_u32[i] = pack_bf16x2(prob[2 * i], prob[2 * i + 1]);
      }
      pb = __builtin_bit_cast(bf16x8, pb_u32);
    }

    lds_barrier();

    if (active_wave) {
      auto load_v = [&](int nb) -> bf16x8 {
        const int col = 16 * nb + v_col0;
        const bf16x4 lo = __builtin_amdgcn_ds_read_tr16_b64_v4bf16((lds_bf16x4*)&s_v[v_key0][col]);
        const bf16x4 hi = __builtin_amdgcn_ds_read_tr16_b64_v4bf16((lds_bf16x4*)&s_v[v_key0 + 16][col]);
        return __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7);
      };
      bf16x8 v_cur = load_v(0);
#pragma unroll
      for (int nb = 0; nb < 31; ++nb) {
        const bf16x8 v_next = load_v(nb + 1);
        acc[nb] = mfma_bf16(v_cur, pb, acc[nb]);
        v_cur = v_next;
      }
      acc[31] = mfma_bf16(v_cur, pb, acc[31]);
    }
  }

  if (!active_wave) return;
  const float l_tot = xsum16(xsum32(l_i));
  if (!head_ok) return;

  if constexpr (kSplit) {
    const int64_t ps = (static_cast<int64_t>(r) * gridDim.y + blockIdx.y) * p.H + head;
    float* ap = p.part_acc + ps * kDv + 4 * g;
#pragma unroll
    for (int nb = 0; nb < 32; ++nb) {
      *reinterpret_cast<floatx4*>(ap + 16 * nb) = acc[nb];
    }
    if (g == 0) {
      p.part_m[ps] = m_i;
      p.part_l[ps] = l_tot;
    }
    return;
  }

  const float inv = l_tot > 0.0f ? 1.0f / l_tot : 0.0f;
  __bf16* op = p.out + (static_cast<int64_t>(r) * p.H + head) * kDv + 4 * g;
#pragma unroll
  for (int nb = 0; nb < 32; ++nb) {
    const uint32_t out_u32[2] = {
        pack_bf16x2(acc[nb][0] * inv, acc[nb][1] * inv),
        pack_bf16x2(acc[nb][2] * inv, acc[nb][3] * inv),
    };
    *reinterpret_cast<bf16x4*>(op + 16 * nb) = __builtin_bit_cast(bf16x4, out_u32);
  }
  if (g == 0) {
    p.lse[static_cast<int64_t>(r) * p.H + head] = (l_tot > 0.0f) ? (m_i + log2f(l_tot)) * kLn2 : -INFINITY;
  }
}

__global__ __launch_bounds__(128) void sparse_mla_decode_mxfp4_combine_kernel(const Params p, int splits) {
  const int r = static_cast<int>(blockIdx.x) / p.H;
  const int h = static_cast<int>(blockIdx.x) - r * p.H;
  const int d = threadIdx.x * 4;
  const int64_t base = static_cast<int64_t>(r) * splits * p.H + h;

  float m = -INFINITY;
  for (int s = 0; s < splits; ++s) {
    m = fmaxf(m, p.part_m[base + static_cast<int64_t>(s) * p.H]);
  }
  const float m_use = (m == -INFINITY) ? 0.0f : m;
  float l = 0.0f;
  floatx4 o = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int s = 0; s < splits; ++s) {
    const int64_t ps = base + static_cast<int64_t>(s) * p.H;
    const float scale = __builtin_amdgcn_exp2f(p.part_m[ps] - m_use);
    l += p.part_l[ps] * scale;
    o += *reinterpret_cast<const floatx4*>(p.part_acc + ps * kDv + d) * scale;
  }

  const float inv = (l > 0.0f) ? 1.0f / l : 0.0f;
  const uint32_t out_u32[2] = {
      pack_bf16x2(o[0] * inv, o[1] * inv),
      pack_bf16x2(o[2] * inv, o[3] * inv),
  };
  *reinterpret_cast<bf16x4*>(p.out + (static_cast<int64_t>(r) * p.H + h) * kDv + d) =
      __builtin_bit_cast(bf16x4, out_u32);
  if (threadIdx.x == 0) {
    p.lse[static_cast<int64_t>(r) * p.H + h] = (l > 0.0f) ? (m + log2f(l)) * kLn2 : -INFINITY;
  }
}

#else

template <bool kSplit, bool kWideRows>
__global__ __launch_bounds__(kThreads, 2) void sparse_mla_decode_mxfp4_kernel(const Params) {}

__global__ __launch_bounds__(128) void sparse_mla_decode_mxfp4_combine_kernel(const Params, int) {}

#endif

}  // namespace sglang::sparse_mla_decode_mxfp4_gfx950

namespace sglang {

struct SparseMlaDecodeMxfp4Gfx950Kernel {
  static void
  run(const tvm::ffi::TensorView q_nope,
      const tvm::ffi::TensorView q_rope,
      const tvm::ffi::TensorView kv,
      const tvm::ffi::TensorView indices,
      const tvm::ffi::TensorView topk_length,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView lse,
      const tvm::ffi::Optional<tvm::ffi::TensorView> part_acc,
      const tvm::ffi::Optional<tvm::ffi::TensorView> part_ml,
      const double sm_scale,
      const int64_t num_splits) {
    using namespace host;
    namespace k = sparse_mla_decode_mxfp4_gfx950;

    const DLDevice dev = q_nope.device();
    RuntimeCheck(dev.device_type == kDLGPU, "q_nope must be on GPU");
    RuntimeCheck(
        is_type<bf16_t>(q_nope.dtype()) && is_type<bf16_t>(q_rope.dtype()), "q_nope and q_rope must be bfloat16");
    RuntimeCheck(is_type<uint8_t>(kv.dtype()), "kv must be uint8");
    RuntimeCheck(
        is_type<int32_t>(indices.dtype()) && is_type<int32_t>(topk_length.dtype()),
        "indices and topk_length must be int32");

    RuntimeCheck(q_nope.ndim() == 3 && q_nope.size(2) == k::kDv && q_nope.stride(2) == 1, "q_nope must be [R, H, 512]");
    const int64_t R = q_nope.size(0);
    const int64_t H = q_nope.size(1);
    RuntimeCheck(H >= 1 && H <= 128, "H must be in [1, 128], got ", H);
    RuntimeCheck(R >= 0 && R <= static_cast<int64_t>(UINT32_MAX / k::kThreads), "R exceeds HIP grid X limit");
    RuntimeCheck(num_splits >= 1 && num_splits <= 65535, "num_splits must fit grid.y, got ", num_splits);
    if (num_splits > 1) {
      RuntimeCheck(R * H <= static_cast<int64_t>(UINT32_MAX / 128), "R * H exceeds combine HIP grid X limit");
    }

    RuntimeCheck(
        q_rope.ndim() == 3 && q_rope.size(0) == R && q_rope.size(1) == H && q_rope.size(2) == k::kDr &&
            q_rope.stride(2) == 1,
        "q_rope must be [R, H, 64]");
    RuntimeCheck(
        q_nope.stride(0) % 8 == 0 && q_nope.stride(1) % 8 == 0 && q_rope.stride(0) % 8 == 0 &&
            q_rope.stride(1) % 8 == 0 && reinterpret_cast<uintptr_t>(q_nope.data_ptr()) % 16 == 0 &&
            reinterpret_cast<uintptr_t>(q_rope.data_ptr()) % 16 == 0,
        "query strides and base must keep 16-B alignment");

    RuntimeCheck(
        kv.ndim() == 3 && kv.size(1) == 1 && kv.size(2) == k::kRow && kv.stride(2) == 1, "kv must be [N, 1, 400]");
    const int64_t kv_stride_b = kv.stride(0);
    RuntimeCheck(kv_stride_b >= k::kRow && kv_stride_b % 16 == 0, "KV byte stride must be >= 400 and 16-B aligned");
    RuntimeCheck(reinterpret_cast<uintptr_t>(kv.data_ptr()) % 16 == 0, "KV base must be 16-B aligned");

    RuntimeCheck(
        indices.ndim() == 2 && indices.size(0) == R && is_dense_or_empty(indices),
        "indices must be contiguous [R, topk]");
    const int64_t topk = indices.size(1);
    RuntimeCheck(topk >= 0 && topk <= 0x7fffffffLL - k::kKeys, "invalid topk: ", topk);

    RuntimeCheck(
        topk_length.ndim() == 1 && topk_length.size(0) >= R && (topk_length.size(0) <= 1 || topk_length.stride(0) == 1),
        "topk_length must be contiguous 1-D with len >= R");

    RuntimeCheck(
        out.ndim() == 3 && out.size(0) == R && out.size(1) == H && out.size(2) == k::kDv && is_dense_or_empty(out),
        "out must be contiguous [R, H, 512]");
    RuntimeCheck(
        lse.ndim() == 2 && lse.size(0) == R && lse.size(1) == H && is_dense_or_empty(lse),
        "lse must be contiguous [R, H]");

    if (R == 0) return;

    k::Params p{};
    p.q_nope = static_cast<const __bf16*>(q_nope.data_ptr());
    p.q_rope = static_cast<const __bf16*>(q_rope.data_ptr());
    p.kv = static_cast<const uint8_t*>(kv.data_ptr());
    p.idx = static_cast<const int32_t*>(indices.data_ptr());
    p.topk_length = static_cast<const int32_t*>(topk_length.data_ptr());
    p.kv_rows = kv.size(0);
    p.kv_stride_b = kv_stride_b;
    p.out = static_cast<__bf16*>(out.data_ptr());
    p.lse = static_cast<float*>(lse.data_ptr());
    p.sqn_r = q_nope.stride(0);
    p.sqn_h = q_nope.stride(1);
    p.sqr_r = q_rope.stride(0);
    p.sqr_h = q_rope.stride(1);
    p.H = static_cast<int>(H);
    p.topk = static_cast<int>(topk);
    p.qk_scale = static_cast<float>(sm_scale * k::kLog2e);

    const bool wide = wide_rows(kv);
    if (num_splits == 1) {
      const auto kernel =
          wide ? k::sparse_mla_decode_mxfp4_kernel<false, true> : k::sparse_mla_decode_mxfp4_kernel<false, false>;
      LaunchKernel(static_cast<uint32_t>(R), k::kThreads, dev)(kernel, p);
      return;
    }

    RuntimeCheck(part_acc.has_value() && part_ml.has_value(), "split workspaces required when num_splits > 1");
    const tvm::ffi::TensorView acc_tv = part_acc.value();
    const tvm::ffi::TensorView ml_tv = part_ml.value();
    RuntimeCheck(is_dense_or_empty(acc_tv) && is_dense_or_empty(ml_tv), "workspaces must be contiguous");
    const int64_t parts = R * num_splits * H;
    RuntimeCheck(acc_tv.numel() >= parts * k::kDv && ml_tv.numel() >= 2 * parts, "workspace too small");

    p.part_acc = static_cast<float*>(acc_tv.data_ptr());
    p.part_m = static_cast<float*>(ml_tv.data_ptr());
    p.part_l = p.part_m + parts;

    const auto kernel =
        wide ? k::sparse_mla_decode_mxfp4_kernel<true, true> : k::sparse_mla_decode_mxfp4_kernel<true, false>;
    LaunchKernel(dim3(static_cast<uint32_t>(R), static_cast<uint32_t>(num_splits)), k::kThreads, dev)(kernel, p);
    LaunchKernel(static_cast<uint32_t>(R * H), 128, dev)(
        k::sparse_mla_decode_mxfp4_combine_kernel, p, static_cast<int>(num_splits));
  }

 private:
  static bool is_dense_or_empty(const tvm::ffi::TensorView tv) {
    return tv.numel() == 0 || tv.is_contiguous();
  }

  static bool wide_rows(const tvm::ffi::TensorView kv) {
    namespace k = sparse_mla_decode_mxfp4_gfx950;
    constexpr int64_t kMaxI31 = 0x7fffffffLL;
    const int64_t rows = kv.size(0);
    const int64_t stride = kv.stride(0);
    return rows > 0 && (stride > kMaxI31 || (rows - 1) > (kMaxI31 - k::kRow) / stride);
  }
};

}  // namespace sglang
