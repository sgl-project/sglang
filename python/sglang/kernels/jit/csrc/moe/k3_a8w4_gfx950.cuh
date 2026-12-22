// Portions adapted from https://github.com/moonmath-ai/amd-kernels (MIT License).
//
// Copyright (c) 2026 The MoonMath.ai
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

/// Kimi-K3 routed-expert grouped GEMMs for gfx950: MXFP8 activations x MXFP4 weights (A8W4) on the
/// scaled MFMA (v_mfma_scale_f32_16x16x128_f8f6f4), reading AITER's preshuffled K3 weights in place.
///
/// Structure ported from moonmath-ai/amd-kernels csrc/gfx942/mxfp4_moe_{gateup,down}.hip (MIT):
/// weights stream from global straight into MFMA operand registers and never touch LDS; in gate/up
/// every steady-state load is inline asm and every vmcnt wait is a literal placed by hand.
///
///   gateup: inter[p] = MXFP8(SiTUv2(x[tok(p)] @ Wg[e]^T, x[tok(p)] @ Wu[e]^T))   p = sorted row
///   down:   y[p] = bf16(inter[p] @ W2[e]^T), y as [N / 512][sorted rows][512]
///   reduce: out[tok] = bf16(sum_slot w[tok][slot] * y[pos[tok * topk + slot]])   (fp32 sum)
///
/// Operand layouts of the 16x16x128 scaled MFMA, as used by AITER's FlyDSL A8W4 MoE:
///   weights (A, fp4): lane l holds row l%16, k 32*(l/16) .. +31, 16 contiguous bytes
///   activations (B, fp8): lane l holds column l%16, k 16*(l/16) .. +15 and 64 + 16*(l/16) .. +15
///   scales: lane l supplies the E8M0 of its row/column and K block l/16; opsel picks the byte
///   result: lane l holds C[4*(l/16) + v][l%16], v = 0..3 -> 4 consecutive weight rows of one token

#pragma once

#ifndef USE_ROCM
#error "k3_a8w4_gfx950.cuh targets gfx950: it uses the f8f6f4 scaled MFMA"
#endif

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <hip/hip_runtime.h>
#include <tvm/ffi/container/tensor.h>

#include <stdint.h>
#include <type_traits>
#include <utility>

namespace sglang::k3_a8w4 {

typedef unsigned int u32;
typedef u32 u32x2 __attribute__((ext_vector_type(2)));
typedef u32 u32x4 __attribute__((ext_vector_type(4)));
typedef int i32x4 __attribute__((ext_vector_type(4)));
typedef int i32x8 __attribute__((ext_vector_type(8)));
typedef float f32x4 __attribute__((ext_vector_type(4)));

constexpr int kKStep = 128;             // k of one MFMA
constexpr int kTileBytes = 1024;        // one 16-row x 128-k MXFP4 tile in AITER's (16, 16) preshuffle
constexpr u32 kSrdWord3 = 0x00020000u;  // raw 32-bit data format, as AITER/CK use on gfx9
constexpr u32 kOffDrop = 0xFFFFFFFFu;   // an offset every SRD range check rejects

// ---------------------------------------------------------------------------------------------
// Buffer-resource memory ops. A voffset at or past num_records loads 0 or drops the store, so
// padded rows cost no branch. The soffset is added to the address but not range-checked.
// ---------------------------------------------------------------------------------------------
SGL_DEVICE __amdgpu_buffer_rsrc_t make_rsrc(const void* p, uint64_t bytes) {
  const u32 n = bytes > 0xFFFFFFFFull ? 0xFFFFFFFFu : (u32)bytes;
  return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(p), 0, n, kSrdWord3);
}

SGL_DEVICE u32x4 ld_b128(__amdgpu_buffer_rsrc_t r, u32 voff, u32 soff) {
  u32x4 v;
  asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen"  // codespell:ignore offen

               : "=v"(v)
               : "v"(voff), "s"(r), "s"(soff)
               : "memory");
  return v;
}

SGL_DEVICE u32 ld_b32(__amdgpu_buffer_rsrc_t r, u32 voff, u32 soff) {
  u32 v;
  asm volatile("buffer_load_dword %0, %1, %2, %3 offen"  // codespell:ignore offen

               : "=v"(v)
               : "v"(voff), "s"(r), "s"(soff)
               : "memory");
  return v;
}

SGL_DEVICE void st_b32(__amdgpu_buffer_rsrc_t r, u32 v, u32 voff) {
  asm volatile("buffer_store_dword %0, %1, %2, 0 offen"  // codespell:ignore offen
               ::"v"(v),
               "v"(voff),
               "s"(r)
               : "memory");
}

SGL_DEVICE void st_b8(__amdgpu_buffer_rsrc_t r, u32 v, u32 voff) {
  asm volatile("buffer_store_byte %0, %1, %2, 0 offen"  // codespell:ignore offen
               ::"v"(v),
               "v"(voff),
               "s"(r)
               : "memory");
}

template <int N>
SGL_DEVICE void wait_vmcnt() {
  static_assert(N >= 0 && N <= 63, "vmcnt is a 6-bit field");
  asm volatile("s_waitcnt vmcnt(%c0)" ::"i"(N) : "memory");
}

// vmcnt waits that name the register they guard as a read-write operand, so no use of it can be
// scheduled above the wait. Repeating one for each register of a group costs a satisfied
// s_waitcnt apiece.
template <int N>
SGL_DEVICE void guard(u32x4& v) {
  asm volatile("s_waitcnt vmcnt(%c1)" : "+v"(v) : "n"(N) : "memory");
}

template <int N>
SGL_DEVICE void guard(u32& v) {
  asm volatile("s_waitcnt vmcnt(%c1)" : "+v"(v) : "n"(N) : "memory");
}

// Only the LDS half of __syncthreads: the weight stream keeps flying through it.
SGL_DEVICE void lds_barrier() {
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

SGL_DEVICE u32 to_sgpr(u32 v) {
  return __builtin_amdgcn_readfirstlane(v);
}

// MI300-class parts deal workgroups to their eight XCDs round-robin. Re-linearising gives each
// die a contiguous run of blocks, so one expert's m-blocks share one L2. A bijection on [0, live).
SGL_DEVICE int xcd_linear(int live) {
  constexpr u32 kXcd = 8;
  const u32 lin = blockIdx.x;
  if (lin >= (u32)live) return -1;
  const u32 per = (u32)live / kXcd, rem = (u32)live % kXcd;
  const u32 die = lin % kXcd, seq = lin / kXcd;
  return (int)(die * per + (die < rem ? die : rem) + seq);
}

// Weights are the MFMA A operand (fp4, cbsz 4), activations the B operand (fp8, blgp 0).
template <int OPSEL_W, int OPSEL_A>
SGL_DEVICE f32x4 mfma_a8w4(u32x4 w, u32x4 a_lo, u32x4 a_hi, f32x4 c, u32 scale_w, u32 scale_a) {
  const i32x4 w4 = __builtin_bit_cast(i32x4, w);
  const i32x8 wv = __builtin_shufflevector(w4, w4, 0, 1, 2, 3, -1, -1, -1, -1);
  const i32x4 lo = __builtin_bit_cast(i32x4, a_lo), hi = __builtin_bit_cast(i32x4, a_hi);
  const i32x8 a8 = __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7);
  return __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(
      wv, a8, c, 4, 0, OPSEL_W, (int)scale_w, OPSEL_A, (int)scale_a);
}

// A4W4: weights (A, fp4, cbsz 4) x activations (B, fp4, blgp 4) at 2x gfx950 MFMA peak (16 cyc).
template <int OPSEL_W, int OPSEL_A>
SGL_DEVICE f32x4 mfma_a4w4(u32x4 w, u32x4 a, f32x4 c, u32 scale_w, u32 scale_a) {
  const i32x4 w4 = __builtin_bit_cast(i32x4, w);
  const i32x8 wv = __builtin_shufflevector(w4, w4, 0, 1, 2, 3, -1, -1, -1, -1);
  const i32x4 a4 = __builtin_bit_cast(i32x4, a);
  const i32x8 av = __builtin_shufflevector(a4, a4, 0, 1, 2, 3, -1, -1, -1, -1);
  return __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(
      wv, av, c, 4, 4, OPSEL_W, (int)scale_w, OPSEL_A, (int)scale_a);
}

SGL_DEVICE void st_b16(__amdgpu_buffer_rsrc_t r, u32 v, u32 voff) {
  asm volatile("buffer_store_short %0, %1, %2, 0 offen"  // codespell:ignore offen
               ::"v"(v),
               "v"(voff),
               "s"(r)
               : "memory");
}

// Bank-conflict-free LDS offset of 16-byte chunk c (0..3) of row r in a 64-byte-per-row FP4 slab.
// Across any 8 consecutive rows, XORing c with (r & 3) ^ ((r >> 2) & 1) hits all 32 distinct banks.
SGL_DEVICE int a_slab_off_fp4(int r, int c) {
  return r * 64 + ((c ^ (r & 3) ^ ((r >> 2) & 1)) << 4);
}

// ---------------------------------------------------------------------------------------------
// Numerics shared with AITER's A8W4 SiTUv2 path.
// ---------------------------------------------------------------------------------------------
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kFp8Max = 448.0f;

SGL_DEVICE float tanh_aiter(float x) {
  const float e = __builtin_amdgcn_exp2f(__builtin_fabsf(x) * (float)(-2.0 * 1.4426950408889634));
  const float t = (1.0f - e) * __builtin_amdgcn_rcpf(1.0f + e);
  return x > 0.0f ? t : -t;
}

SGL_DEVICE float situ_v2(float g, float u, float beta, float inv_beta, float lbeta, float inv_lbeta) {
  const float sg = __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(g * -kLog2e));
  const float a = (beta * tanh_aiter(g * inv_beta)) * sg;
  return (a * lbeta) * tanh_aiter(u * inv_lbeta);
}

// Biased exponent of the smallest power of two >= v, clamped to [1, 254].
SGL_DEVICE u32 e8m0_ceil(float v) {
  const u32 b = __builtin_bit_cast(u32, v);
  int e = (int)((b >> 23) & 0xFF) + ((b & 0x7FFFFF) != 0 ? 1 : 0);
  e = e < 1 ? 1 : (e > 254 ? 254 : e);
  return (u32)e;
}

SGL_DEVICE float rcp_pow2(u32 code) {
  return __builtin_bit_cast(float, (254u - code) << 23);
}

SGL_DEVICE float clamp_fp8(float v) {
  return __builtin_fminf(__builtin_fmaxf(v, -kFp8Max), kFp8Max);
}

// Four in-range f32 -> four OCP E4M3 bytes, RNE.
SGL_DEVICE u32 fp8x4(float a, float b, float c, float d) {
  const int lo = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
  return (u32)__builtin_amdgcn_cvt_pk_fp8_f32(c, d, lo, true);
}

typedef __bf16 bf16x2 __attribute__((ext_vector_type(2)));
typedef float f32x2 __attribute__((ext_vector_type(2)));

// Pack four in-range fp32 values into four int8 bytes (RNE) using v_cvt_i32_f32 + v_perm_b32.
SGL_DEVICE u32 pack_i8x4(float a, float b, float c, float d) {
  const u32 i0 = (u32)(int32_t)__float2int_rn(a);
  const u32 i1 = (u32)(int32_t)__float2int_rn(b);
  const u32 i2 = (u32)(int32_t)__float2int_rn(c);
  const u32 i3 = (u32)(int32_t)__float2int_rn(d);
  const u32 lo = __builtin_amdgcn_perm(i1, i0, 0x00000400u);
  const u32 hi = __builtin_amdgcn_perm(i3, i2, 0x00000400u);
  return __builtin_amdgcn_perm(hi, lo, 0x05040100u);
}

// v_cvt_pk_bf16_f32: RNE under the default round mode.
SGL_DEVICE u32 bf16x2_rne(float lo, float hi) {
  return __builtin_bit_cast(u32, __builtin_convertvector((f32x2){lo, hi}, bf16x2));
}

// =============================================================================================
// gate/up: one workgroup = BM sorted rows of one expert x BN inter columns (gate and up both).
// Wave w owns NT consecutive 16-column tiles; NT is even so a wave holds whole 32-column MXFP8
// groups of the output and quantizes them without leaving registers.
// =============================================================================================
struct GateUpParams {
  const uint8_t* a;        // [T, K] e4m3
  const uint8_t* a_scale;  // [T, K/32] e8m0
  const uint8_t* w;        // [E, 2I, K/2]: AITER shuffle_weight(is_guinterleave, gate_up=True)
  const uint8_t* w_scale;  // [E * 2I, K/32]: AITER shuffle_scale(is_guinterleave, gate_up=True)
  const int* sorted_ids;   // (slot << 24) | token, padding = token >= T
  const int* expert_ids;   // per BM block
  const int* num_valid;    // [0]: sorted rows including padding
  uint8_t* inter;          // [max_sorted, I] e4m3
  uint8_t* inter_scale;    // [max_sorted, I/32] e8m0
  int T, K, I, E, max_blocks;
  float beta, inv_beta, lbeta, inv_lbeta;
};

template <int BM, int NW, int NT>
struct GateUpCfg {
  static_assert(BM % 16 == 0 && NT % 2 == 0, "whole row tiles, whole 32-column quant groups");
  static constexpr int NTHR = NW * 64;
  static constexpr int RT = BM / 16;
  static constexpr int BN = NW * NT * 16;
  static constexpr int CHUNKS = BM * (kKStep / 16);  // 16-byte A chunks per k-step slab
  static constexpr int GPT = (CHUNKS + NTHR - 1) / NTHR;
  static constexpr int A_OPS = GPT;
  static constexpr int B_OPS = NT * 3;  // gate + up granule and one scale dword per column tile
  static constexpr int SLAB_OPS = A_OPS + B_OPS;
  static constexpr int SLAB_BYTES = BM * kKStep;
  static_assert(SLAB_OPS + B_OPS <= 63, "vmcnt rungs");
};

// LDS byte offset of 16-byte chunk c of row r in a 128-byte-per-row slab. XOR on the row's low
// bits spreads the 16 rows an MFMA operand read touches over distinct bank groups.
SGL_DEVICE int a_slab_off(int r, int c) {
  return r * kKStep + ((c ^ (r & 7)) << 4);
}

template <int BM, int NW, int NT>
__global__ __launch_bounds__(NW * 64, 1) void gateup_kernel(const GateUpParams p) {
  using C = GateUpCfg<BM, NW, NT>;
  constexpr int RT = C::RT, GPT = C::GPT;

  const int tid = threadIdx.x, lane = tid & 63, wave = (int)to_sgpr((u32)tid >> 6);
  const int lrow = lane & 15, lgrp = lane >> 4;
  const int nblk_n = p.I / C::BN;
  // Metadata the sort did not fill reads as a block past the grid or an expert past E: skip it.
  const int live_m = min((p.num_valid[0] + BM - 1) / BM, p.max_blocks);
  const int lin = xcd_linear(live_m * nblk_n);
  if (lin < 0) return;
  const int pid_m = lin / nblk_n;
  const int pid_n = lin - pid_m * nblk_n;
  const int expert = p.expert_ids[pid_m];
  if (expert < 0 || expert >= p.E) return;

  const int KS = p.K / kKStep;
  extern __shared__ __attribute__((aligned(16))) uint8_t lds[];
  uint8_t* a_lds = lds;                                           // [2][BM][128]
  u32* as_lds = reinterpret_cast<u32*>(lds + 2 * C::SLAB_BYTES);  // [KS/4][BM][4]

  // A scales, once: dword (q, row, j) holds K blocks 4*(4q + i) + j for i = 0..3, so a lane
  // reads one dword per four k-steps and the k-step picks the byte through opsel.
  {
    const int ngrp = KS / 4;
    for (int idx = tid; idx < ngrp * BM; idx += C::NTHR) {
      const int q = idx / BM, row = idx - q * BM;
      const int tok = p.sorted_ids[pid_m * BM + row] & 0xFFFFFF;
      u32x4 d = {0, 0, 0, 0};
      if (tok < p.T) d = *reinterpret_cast<const u32x4*>(p.a_scale + (size_t)tok * (p.K / 32) + q * 16);
      u32x4 o;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        o[j] = ((d[0] >> (8 * j)) & 0xFF) | (((d[1] >> (8 * j)) & 0xFF) << 8) | (((d[2] >> (8 * j)) & 0xFF) << 16) |
               (((d[3] >> (8 * j)) & 0xFF) << 24);
      *reinterpret_cast<u32x4*>(as_lds + (q * BM + row) * 4) = o;
    }
  }

  // A staging: thread owns chunk (tid + g * NTHR) of every slab.
  int st_lds[GPT];
  u32 st_voff[GPT];
  bool st_live[GPT];
#pragma unroll
  for (int g = 0; g < GPT; ++g) {
    const int c = tid + g * C::NTHR;
    st_live[g] = c < C::CHUNKS;
    const int row = st_live[g] ? c / 8 : 0, ch = c % 8;
    const int tok = p.sorted_ids[pid_m * BM + row] & 0xFFFFFF;
    st_voff[g] = (st_live[g] && tok < p.T) ? (u32)tok * (u32)p.K + (u32)(ch * 16) : kOffDrop;
    st_lds[g] = a_slab_off(row, ch);
  }

  const auto a_rsrc = make_rsrc(p.a, (uint64_t)p.T * p.K);
  const uint64_t w_bytes = (uint64_t)2 * p.I * (p.K / 2);
  const uint64_t ws_bytes = (uint64_t)2 * p.I * (p.K / 32);
  const auto w_rsrc = make_rsrc(p.w + (size_t)expert * w_bytes, w_bytes);
  const auto ws_rsrc = make_rsrc(p.w_scale + (size_t)expert * ws_bytes, ws_bytes);

  // Column tile n of the expert: gate block (n, 0) and up block (n, 1), each KS tiles of 1 KB;
  // its scale dwords: (n, k-step pair) blocks of 64 lanes.
  const int ntile0 = pid_n * (C::BN / 16) + wave * NT;
  u32 b_voff[NT][2], s_voff[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) {
#pragma unroll
    for (int gu = 0; gu < 2; ++gu)
      b_voff[t][gu] = (u32)(((ntile0 + t) * 2 + gu) * KS) * kTileBytes + lane * 16;
    s_voff[t] = (u32)((ntile0 + t) * (KS / 2)) * 256 + lane * 4;
  }

  f32x4 acc[RT][NT][2];
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int t = 0; t < NT; ++t)
      acc[r][t][0] = acc[r][t][1] = (f32x4){0.f, 0.f, 0.f, 0.f};

  u32x4 a_ring[2][GPT];
  u32x4 b_ring[2][NT][2];
  u32 s_ring[2][NT];

  auto issue_a = [&](int slot, int slab) {
    const u32 cur = to_sgpr((u32)slab * kKStep);
#pragma unroll
    for (int g = 0; g < GPT; ++g)
      a_ring[slot][g] = ld_b128(a_rsrc, st_voff[g], cur);
  };
  auto issue_b = [&](int slot, int slab) {
    const u32 bcur = to_sgpr((u32)slab * kTileBytes);
    const u32 scur = to_sgpr((u32)(slab >> 1) * 256);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      b_ring[slot][t][0] = ld_b128(w_rsrc, b_voff[t][0], bcur);
      b_ring[slot][t][1] = ld_b128(w_rsrc, b_voff[t][1], bcur);
      s_ring[slot][t] = ld_b32(ws_rsrc, s_voff[t], scur);
    }
  };
  auto stage_a = [&](int slot) {
#pragma unroll
    for (int g = 0; g < GPT; ++g)
      if (st_live[g]) *reinterpret_cast<u32x4*>(a_lds + slot * C::SLAB_BYTES + st_lds[g]) = a_ring[slot][g];
  };

  auto wait_b = [&](auto slot_tag) {
    constexpr int S = decltype(slot_tag)::value;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      guard<C::SLAB_OPS>(b_ring[S][t][0]);
      guard<C::SLAB_OPS>(b_ring[S][t][1]);
      guard<C::SLAB_OPS>(s_ring[S][t]);
    }
  };
  auto wait_a = [&](auto slot_tag, auto cnt_tag) {
    constexpr int S = decltype(slot_tag)::value;
    constexpr int N = decltype(cnt_tag)::value;
#pragma unroll
    for (int g = 0; g < GPT; ++g)
      guard<N>(a_ring[S][g]);
  };

  u32 asc[RT];
  // One k-step: slab s is in LDS slot s % 2 and B ring slot s % 2. Publishes A(s + 1) and
  // issues A(s + 2) / B(s + 2) into the slots this step frees.
  auto body = [&](auto slot_tag, auto q_tag, int s) {
    constexpr int S = decltype(slot_tag)::value;
    constexpr int Q = decltype(q_tag)::value;
    wait_b(slot_tag);
    if constexpr (Q == 0) {
#pragma unroll
      for (int r = 0; r < RT; ++r)
        asc[r] = as_lds[((s >> 2) * BM + r * 16 + lrow) * 4 + lgrp];
    }
    const uint8_t* slab = a_lds + S * C::SLAB_BYTES;
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      const int row = r * 16 + lrow;
      const u32x4 lo = *reinterpret_cast<const u32x4*>(slab + a_slab_off(row, lgrp));
      const u32x4 hi = *reinterpret_cast<const u32x4*>(slab + a_slab_off(row, lgrp + 4));
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        acc[r][t][0] = mfma_a8w4<S * 2 + 0, Q>(b_ring[S][t][0], lo, hi, acc[r][t][0], s_ring[S][t], asc[r]);
        acc[r][t][1] = mfma_a8w4<S * 2 + 1, Q>(b_ring[S][t][1], lo, hi, acc[r][t][1], s_ring[S][t], asc[r]);
      }
    }
    wait_a(std::integral_constant<int, S ^ 1>{}, std::integral_constant<int, C::B_OPS>{});
    stage_a(S ^ 1);
    // The last two steps re-read slab KS - 1, so every step issues the same ops and no cursor
    // addresses past K: the k-step rides the soffset, which the SRD range check is not relied on for.
    const int next = s + 2 < KS ? s + 2 : KS - 1;
    issue_a(S, next);
    issue_b(S, next);
    lds_barrier();
  };

  // Prime. Issue order must match the body's (A then B per slab): the rungs are FIFO positions.
  issue_a(0, 0);
  issue_b(0, 0);
  issue_a(1, 1);
  issue_b(1, 1);
  wait_a(std::integral_constant<int, 0>{}, std::integral_constant<int, C::B_OPS + C::SLAB_OPS>{});
  stage_a(0);
  __syncthreads();

  for (int s = 0; s < KS; s += 4) {
    body(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, s);
    body(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, s + 1);
    body(std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{}, s + 2);
    body(std::integral_constant<int, 1>{}, std::integral_constant<int, 3>{}, s + 3);
  }
  // Drain naming every ring register: the last re-reads are dead values, and without a use after
  // their landing the allocator hands their registers to the epilogue while the loads are in flight.
#pragma unroll
  for (int sl = 0; sl < 2; ++sl) {
#pragma unroll
    for (int g = 0; g < GPT; ++g)
      guard<0>(a_ring[sl][g]);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      guard<0>(b_ring[sl][t][0]);
      guard<0>(b_ring[sl][t][1]);
      guard<0>(s_ring[sl][t]);
    }
  }

  // Epilogue: SiTUv2, then MXFP8 per 32 inter columns (amax over the wave's tile pair, which
  // lanes l, l^16, l^32, l^48 share), as AITER's stage-1 fp8 output quant.
  const auto i_rsrc = make_rsrc(p.inter, (uint64_t)live_m * BM * p.I);
  const auto is_rsrc = make_rsrc(p.inter_scale, (uint64_t)live_m * BM * (p.I / 32));
#pragma unroll
  for (int r = 0; r < RT; ++r) {
    const u32 prow = (u32)(pid_m * BM + r * 16 + lrow);
#pragma unroll
    for (int g = 0; g < NT / 2; ++g) {
      float h[8];
#pragma unroll
      for (int tt = 0; tt < 2; ++tt)
#pragma unroll
        for (int v = 0; v < 4; ++v)
          h[tt * 4 + v] =
              situ_v2(acc[r][2 * g + tt][0][v], acc[r][2 * g + tt][1][v], p.beta, p.inv_beta, p.lbeta, p.inv_lbeta);
      float amax = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        amax = __builtin_fmaxf(amax, __builtin_fabsf(h[i]));
      amax = __builtin_fmaxf(amax, __shfl_xor(amax, 16));
      amax = __builtin_fmaxf(amax, __shfl_xor(amax, 32));
      const u32 code = e8m0_ceil(__builtin_fmaxf(amax, 1e-10f) * (1.0f / kFp8Max));
      const float inv = rcp_pow2(code);
      const int col = (ntile0 + 2 * g) * 16 + 4 * lgrp;
#pragma unroll
      for (int tt = 0; tt < 2; ++tt) {
        const u32 q = fp8x4(
            clamp_fp8(h[tt * 4 + 0] * inv),
            clamp_fp8(h[tt * 4 + 1] * inv),
            clamp_fp8(h[tt * 4 + 2] * inv),
            clamp_fp8(h[tt * 4 + 3] * inv));
        st_b32(i_rsrc, q, prow * (u32)p.I + (u32)(col + tt * 16));
      }
      if (lgrp == 0) st_b8(is_rsrc, code, prow * (u32)(p.I / 32) + (u32)((ntile0 + 2 * g) / 2));
    }
  }
}

// =============================================================================================
// down, weight-stationary: one workgroup = up to seg_blocks BM-row blocks of one expert x NW * 64 output
// columns. Each wave holds its 64 columns of W2 over all of K in registers, read from HBM once per item,
// and walks the item's blocks with A double-buffered through LDS. A wave writes 128 contiguous bytes
// of each row.
// Memory ops here are compiler-visible builtins: the loop has no weight stream to pipeline by hand.
// =============================================================================================
struct DownParams {
  const uint8_t* inter;        // [max_sorted, I] e4m3
  const uint8_t* inter_scale;  // [max_sorted, I/32] e8m0
  const uint8_t* w;            // [E, N, I/2]: AITER shuffle_weight(is_guinterleave, gate_up=False)
  const uint8_t* w_scale;      // [E * N, pad8(I/32)]: AITER shuffle_scale(is_guinterleave, False)
  const int* sorted_ids;
  const int* expert_ids;
  const int* num_valid;
  int E, max_blocks;
  uint16_t* y;     // [N / BN][y_rows][BN] bf16, sorted rows
  uint8_t* y_i8;   // [N / BN][y_rows][BN] int8, sorted rows (A4W4 compact y path)
  uint16_t* y_sc;  // [N / BN][y_rows][BN / 64] bf16 per-64-col scales (A4W4 compact y path)
  int* pos;        // [T * topk]: sorted row of (tok, slot), for the reduce
  int y_rows;   // = sorted_ids length
  // work list from down_items_kernel: int4 {items, 0, 0, 0}, then per item
  // int4 {expert, first block, end block, 0} covering at most seg_blocks blocks of one expert
  const int4* items;
  int seg_blocks, max_items;
  int T, topk, N, I;
};

// y keeps sorted rows split by the workgroups' column chunks, [N / BN][rows][BN], so a workgroup writes each
// block as one contiguous run; a per-wave LDS transpose makes each store 8 rows x 128 B of whole lines.
template <int BM, int NW, int KS>
struct DownWsCfg {
  static constexpr int NTHR = NW * 64;
  static constexpr int RT = BM / 16;
  static constexpr int NTILE = 4;  // 16-column tiles a wave owns
  static constexpr int BN = NW * NTILE * 16;
  static constexpr int K1 = (KS + 1) / 2;
  static constexpr int A_BYTES = BM * KS * kKStep;  // the block's inter tile, [s][row][128]
  // A arrives by LDS DMA in 1 KB wave loads (64 lanes x 16 B = 8 rows of one k-step)
  static constexpr int A_WLOADS = A_BYTES / 1024;
  static constexpr int WLOADS_PER_WAVE = (A_WLOADS + NW - 1) / NW;
  static constexpr int SLOT_BYTES = A_BYTES + BM * 16 + BM * 4;  // + scale dwords + output row offsets
  static constexpr int XPOSE_BYTES = NW * 16 * NTILE * 16 * 2;   // a wave's 16 rows x 64 bf16
  static constexpr int LDS_BYTES = 2 * SLOT_BYTES + XPOSE_BYTES;
  // whole-line dwordx4 stores a wave issues per block, two per row tile
  static constexpr int STORES = RT * 2;
  static_assert(BM % 8 == 0 && BM <= NTHR, "whole 8-row wave loads, one thread a row");
};

// Builds the weight-stationary down's work list: one item per seg_blocks blocks of an expert, so a hot
// expert's blocks spread over many workgroups instead of streaming through one. One workgroup, E <= 1024.
__global__ __launch_bounds__(1024) void down_items_kernel(
    const int* __restrict__ expert_ids,
    const int* __restrict__ num_valid,
    int bm,
    int max_blocks,
    int E,
    int seg_blocks,
    int4* __restrict__ items) {
  __shared__ int first[1024], last[1024], scan[1024];
  const int t = threadIdx.x;
  const int live_m = min((num_valid[0] + bm - 1) / bm, max_blocks);
  first[t] = 0;
  last[t] = 0;
  __syncthreads();
  // expert ids ascend along the blocks: record where each expert's run starts and ends
  for (int b = t; b < live_m; b += 1024) {
    const int e = expert_ids[b];
    if (e < 0 || e >= E) continue;
    if (b == 0 || expert_ids[b - 1] != e) first[e] = b;
    if (b == live_m - 1 || expert_ids[b + 1] != e) last[e] = b + 1;
  }
  __syncthreads();
  const int lo = first[t], hi = last[t];
  const int segs = (hi - lo + seg_blocks - 1) / seg_blocks;
  scan[t] = segs;
  __syncthreads();
  for (int off = 1; off < 1024; off <<= 1) {
    const int v = t >= off ? scan[t - off] : 0;
    __syncthreads();
    scan[t] += v;
    __syncthreads();
  }
  int4* out = items + 1 + (scan[t] - segs);
  for (int s = 0; s < segs; ++s)
    out[s] = make_int4(t, lo + s * seg_blocks, min(lo + (s + 1) * seg_blocks, hi), 0);
  if (t == 0) items[0] = make_int4(scan[1023], 0, 0, 0);
}

// Adaptive work-list builder for A4W4 down: cold experts (<= 4 blocks) stay in one item so W2 is
// read once, while hot experts (> 4 blocks, e.g. skewed routing) split by seg_hot blocks across CUs.
__global__ __launch_bounds__(1024) void down_items_adaptive_kernel(
    const int* __restrict__ expert_ids,
    const int* __restrict__ num_valid,
    int bm,
    int max_blocks,
    int E,
    int seg_hot,
    int4* __restrict__ items) {
  __shared__ int first[1024], last[1024], scan[1024];
  const int t = threadIdx.x;
  const int live_m = min((num_valid[0] + bm - 1) / bm, max_blocks);
  first[t] = 0;
  last[t] = 0;
  __syncthreads();
  for (int b = t; b < live_m; b += 1024) {
    const int e = expert_ids[b];
    if (e < 0 || e >= E) continue;
    if (b == 0 || expert_ids[b - 1] != e) first[e] = b;
    if (b == live_m - 1 || expert_ids[b + 1] != e) last[e] = b + 1;
  }
  __syncthreads();
  const int lo = first[t], hi = last[t];
  const int nb = hi - lo;
  const int step = (nb > 4) ? seg_hot : 4;
  const int segs = nb > 0 ? (nb + step - 1) / step : 0;
  scan[t] = segs;
  __syncthreads();
  for (int off = 1; off < 1024; off <<= 1) {
    const int v = t >= off ? scan[t - off] : 0;
    __syncthreads();
    scan[t] += v;
    __syncthreads();
  }
  int4* out = items + 1 + (scan[t] - segs);
  for (int s = 0; s < segs; ++s)
    out[s] = make_int4(t, lo + s * step, min(lo + (s + 1) * step, hi), 0);
  if (t == 0) items[0] = make_int4(scan[1023], 0, 0, 0);
}

template <int BM, int NW, int KS>
__global__ __launch_bounds__(NW * 64, 4) void down_ws_kernel(const DownParams p) {
  using C = DownWsCfg<BM, NW, KS>;
  constexpr int RT = C::RT, NTILE = C::NTILE, K1 = C::K1;

  const int tid = threadIdx.x, lane = tid & 63, wave = (int)to_sgpr((u32)tid >> 6);
  const int lrow = lane & 15, lgrp = lane >> 4;
  const int nchunk = p.N / C::BN;
  // Item-major order, so one item's column chunks (and an expert's neighbouring segments) share a die
  // and its inter rows and W2 in L2.
  const int lin = xcd_linear(min(p.items[0].x, p.max_items) * nchunk);
  if (lin < 0) return;
  const int item = lin / nchunk, chunk = lin - item * nchunk;
  const int live_m = min((p.num_valid[0] + BM - 1) / BM, p.max_blocks);
  const int4 work = p.items[1 + item];
  const int expert = (int)to_sgpr((u32)work.x);
  const int blk_lo = (int)to_sgpr((u32)work.y), blk_hi = min((int)to_sgpr((u32)work.z), live_m);
  if (blk_lo >= blk_hi) return;

  extern __shared__ __attribute__((aligned(16))) uint8_t lds[];

  // This wave's W2 columns, all K, scales per tile pair.
  const uint64_t w_bytes = (uint64_t)p.N * (p.I / 2);
  const int ks_pad = ((p.I / 32) + 7) / 8 * 8;
  const uint64_t ws_bytes = (uint64_t)p.N * ks_pad;
  const auto w_rsrc = make_rsrc(p.w + (size_t)expert * w_bytes, w_bytes);
  const auto ws_rsrc = make_rsrc(p.w_scale + (size_t)expert * ws_bytes, ws_bytes);
  const int tile0 = chunk * (C::BN / 16) + wave * NTILE;
  const u32 k1_stride = (u32)(ks_pad / 8);
  u32x4 b[NTILE][KS];
  u32 sc[NTILE / 2][K1];
#pragma unroll
  for (int t = 0; t < NTILE; ++t)
#pragma unroll
    for (int s = 0; s < KS; ++s)
      b[t][s] = __builtin_bit_cast(
          u32x4,
          __builtin_amdgcn_raw_buffer_load_b128(w_rsrc, (u32)(((tile0 + t) * KS + s) * kTileBytes + lane * 16), 0, 0));
#pragma unroll
  for (int q = 0; q < NTILE / 2; ++q)
#pragma unroll
    for (int k1 = 0; k1 < K1; ++k1)
      sc[q][k1] = __builtin_amdgcn_raw_buffer_load_b32(
          ws_rsrc, (((u32)(tile0 / 2 + q) * k1_stride + k1) * 64 + lane) * 4, 0, 0);

  const auto a_rsrc = make_rsrc(p.inter, (uint64_t)live_m * BM * p.I);
  const auto as_rsrc = make_rsrc(p.inter_scale, (uint64_t)live_m * BM * (p.I / 32));
  const uint64_t y_chunk_bytes = (uint64_t)p.y_rows * (uint64_t)C::BN * 2u;
  const auto y_rsrc = make_rsrc(p.y + (size_t)chunk * (size_t)p.y_rows * (size_t)C::BN, y_chunk_bytes);

  // A of block blk -> LDS slot by DMA: wave load g covers k-step s, rows 8 * rg .. + 7; lane l lands at
  // byte 16 l of it = row 8 rg + l / 8, swizzled chunk l % 8, so it fetches chunk (l % 8) ^ (row & 7).
  // The DMA is inline asm: as a builtin the waitcnt pass cannot tell the slots apart and would wait for
  // the next block's A before reading this one's. It writes LDS only, so no register can be reused early.
  u32 st_sc[KS];
  int st_sid = 0;
  const u32 lds_base = (u32)(uintptr_t)(__attribute__((address_space(3))) uint8_t*)lds;
  auto load_block = [&](int blk, int slot) {
#pragma unroll
    for (int i = 0; i < C::WLOADS_PER_WAVE; ++i) {
      const int g = wave + i * NW;
      if (C::A_WLOADS % NW != 0 && g >= C::A_WLOADS) break;  // wave-uniform
      const int s = g / (BM / 8), rg = g - s * (BM / 8);
      const int row = rg * 8 + (lane >> 3), cc = (lane & 7) ^ (row & 7);
      const u32 off = (u32)(blk * BM + row) * (u32)p.I + (u32)(s * kKStep + cc * 16);
      const u32 dst = to_sgpr(lds_base + (u32)(slot * C::SLOT_BYTES + s * BM * kKStep + rg * 1024));
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, 0 offen lds"  // codespell:ignore offen
                   ::"v"(off),
                   "s"(dst),
                   "s"(a_rsrc)
                   : "memory", "m0");
    }
    if (tid < BM) {
      const int prow = blk * BM + tid;
#pragma unroll
      for (int i = 0; i < KS; ++i)  // the row's 4 * KS scale bytes, one dword a k-step
        st_sc[i] = __builtin_amdgcn_raw_buffer_load_b32(as_rsrc, (u32)prow * (u32)(p.I / 32) + 4 * i, 0, 0);
      st_sid = p.sorted_ids[prow];  // decoded at staging, so the loop does not wait on it early
    }
  };
  // Scales and output rows of block blk (registers -> LDS); the A DMA must have landed before the barrier.
  auto stage_block = [&](int slot, int blk) {
    uint8_t* base = lds + slot * C::SLOT_BYTES;
    if (tid < BM) {
      // dword j of the row: the scales of K blocks j, 4 + j, 8 + j(, 12 + j) -> opsel = k-step
      u32x4 o;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        u32 v = 0;
#pragma unroll
        for (int i = 0; i < KS; ++i)
          v |= ((st_sc[i] >> (8 * j)) & 0xFF) << (8 * i);
        o[j] = v;
      }
      *reinterpret_cast<u32x4*>(base + C::A_BYTES + tid * 16) = o;
      const int tok = st_sid & 0xFFFFFF, topk_slot = (int)((u32)st_sid >> 24);
      const int prow = blk * BM + tid;
      const u32 yoff = (u32)prow * (u32)C::BN * 2u;
      *reinterpret_cast<u32*>(base + C::A_BYTES + BM * 16 + tid * 4) = tok < p.T ? yoff : kOffDrop;
      if (chunk == 0 && tok < p.T) p.pos[tok * p.topk + topk_slot] = prow;
    }
  };

  auto compute_block = [&](int slot) {
    const uint8_t* base = lds + slot * C::SLOT_BYTES;
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      const int row = r * 16 + lrow;
      const u32 asc = *reinterpret_cast<const u32*>(base + C::A_BYTES + row * 16 + lgrp * 4);
      f32x4 acc[NTILE];
#pragma unroll
      for (int t = 0; t < NTILE; ++t)
        acc[t] = (f32x4){0.f, 0.f, 0.f, 0.f};
      // one k-step of A at a time: 8 VGPRs live instead of 8 * KS
      auto kstep = [&](auto s_tag) {
        constexpr int s = decltype(s_tag)::value;
        const u32x4 a_lo = *reinterpret_cast<const u32x4*>(base + s * BM * kKStep + a_slab_off(row, lgrp));
        const u32x4 a_hi = *reinterpret_cast<const u32x4*>(base + s * BM * kKStep + a_slab_off(row, lgrp + 4));
#pragma unroll
        for (int t = 0; t < NTILE; ++t)
          acc[t] = (t & 1) ? mfma_a8w4<(s & 1) * 2 + 1, s>(b[t][s], a_lo, a_hi, acc[t], sc[t >> 1][s >> 1], asc)
                           : mfma_a8w4<(s & 1) * 2 + 0, s>(b[t][s], a_lo, a_hi, acc[t], sc[t >> 1][s >> 1], asc);
      };
      [&]<int... Ss>(std::integer_sequence<int, Ss...>) {
        (kstep(std::integral_constant<int, Ss>{}), ...);
      }(std::make_integer_sequence<int, KS>{});
      // lane (row, j) holds columns 16 t + 4 j .. +3: into the wave's [16][128 B] tile (16 B chunks
      // XOR-swizzled by row), then back out as 16 B of one row a lane, 8 whole rows a store
      uint8_t* xs = lds + 2 * C::SLOT_BYTES + wave * (16 * NTILE * 16 * 2);
#pragma unroll
      for (int t = 0; t < NTILE; ++t) {
        const u32x2 v = {bf16x2_rne(acc[t][0], acc[t][1]), bf16x2_rne(acc[t][2], acc[t][3])};
        const int ch = t * 2 + (lgrp >> 1);
        *reinterpret_cast<u32x2*>(xs + lrow * 128 + ((ch ^ (lrow & 7)) << 4) + (lgrp & 1) * 8) = v;
      }
      __builtin_amdgcn_wave_barrier();
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int c = k * 64 + lane, rr = c >> 3, cc = c & 7;
        const u32x4 v = *reinterpret_cast<const u32x4*>(xs + rr * 128 + ((cc ^ (rr & 7)) << 4));
        const u32 yr = *reinterpret_cast<const u32*>(base + C::A_BYTES + BM * 16 + (r * 16 + rr) * 4);
        const u32 off = yr == kOffDrop ? kOffDrop : yr + (u32)(wave * NTILE * 16 + cc * 8) * 2u;
        __builtin_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(u32x4, v), y_rsrc, off, 0, 0);
      }
      __builtin_amdgcn_wave_barrier();  // the next row tile reuses the wave's tile
    }
  };

  load_block(blk_lo, 0);
  // vmcnt(0) through the builtin, so the waitcnt pass knows the weights have landed and stops
  // re-waiting for them (and for the previous block's stores) at the top of every block.
  __builtin_amdgcn_s_waitcnt(0x0F70);
  stage_block(0, blk_lo);
  __syncthreads();
  for (int blk = blk_lo; blk < blk_hi; ++blk) {
    const int slot = (blk - blk_lo) & 1;
    const bool more = blk + 1 < blk_hi;
    if (more) load_block(blk + 1, slot ^ 1);
    compute_block(slot);
    if (more) {
      stage_block(slot ^ 1, blk + 1);
      // the next block's A DMA: issued before this block's STORES stores (and, in the first wave,
      // its scale loads), so at most that many newer ops may still be in flight
      wait_vmcnt<C::STORES>();
    }
    __syncthreads();
  }
}

// =============================================================================================
// reduce: out[tok][n] = bf16(sum_slot w[tok][slot] * y[pos[tok * topk + slot]][n]), fp32 in slot order.
// =============================================================================================
template <int TOPK>
__global__ __launch_bounds__(256) void reduce_kernel(
    const uint16_t* __restrict__ y,
    uint64_t y_bytes,
    const float* __restrict__ w,
    const int* __restrict__ pos,
    uint16_t* __restrict__ out,
    int N,
    long ldo,
    int chunk_cols,
    int y_rows) {
  const int tok = blockIdx.x;
  const float* wt = w + (size_t)tok * TOPK;
  const bool per_chunk_rsrc = chunk_cols >= 512 && (chunk_cols & 511) == 0;
  const uint64_t y_chunk_bytes = (uint64_t)y_rows * (uint64_t)chunk_cols * 2u;
  const auto y_rsrc_full = make_rsrc(y, y_bytes);
  float ws[TOPK];
  u32 row_off[TOPK];  // byte offset of each slot's row within its column chunk
#pragma unroll
  for (int s = 0; s < TOPK; ++s) {
    ws[s] = wt[s];
    // y is [N / chunk_cols][y_rows][chunk_cols]; the never-taken pos / chunk_cols fallbacks keep VGPR use down
    row_off[s] = (pos ? (u32)pos[tok * TOPK + s] : (u32)(tok * TOPK + s)) * (u32)(chunk_cols ? chunk_cols : N) * 2u;
  }
  for (int c = threadIdx.x; c < N / 8; c += blockDim.x) {
    __amdgpu_buffer_rsrc_t y_rsrc = y_rsrc_full;
    u32 col_off;
    if (per_chunk_rsrc) {
      // chunk_cols is a multiple of 512 (64 lanes x 8 bf16), so every lane in a wave64 shares one chunk
      const u32 chunk = to_sgpr((u32)(c * 8 / chunk_cols));
      y_rsrc = make_rsrc(y + (size_t)chunk * (size_t)y_rows * (size_t)chunk_cols, y_chunk_bytes);
      col_off = (u32)(c * 8 % chunk_cols) * 2u;
    } else {
      col_off =
          chunk_cols ? ((u32)(c * 8 / chunk_cols) * (u32)y_rows * (u32)chunk_cols + (u32)(c * 8 % chunk_cols)) * 2u
                     : (u32)c * 16u;
    }
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < TOPK; ++s) {
      // aux 2 = nt on gfx950: y is read once
      const u32x4 v =
          __builtin_bit_cast(u32x4, __builtin_amdgcn_raw_buffer_load_b128(y_rsrc, row_off[s] + col_off, 0, 2));
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc[2 * i] += ws[s] * __builtin_bit_cast(float, v[i] << 16);
        acc[2 * i + 1] += ws[s] * __builtin_bit_cast(float, v[i] & 0xFFFF0000u);
      }
    }
    const u32x4 o = {
        bf16x2_rne(acc[0], acc[1]), bf16x2_rne(acc[2], acc[3]), bf16x2_rne(acc[4], acc[5]), bf16x2_rne(acc[6], acc[7])};
    *reinterpret_cast<u32x4*>(out + (size_t)tok * ldo + c * 8) = o;
  }
}

// =============================================================================================
// sort: AITER moe_sorting's output for this path (sorted_ids = (slot << 24) | token, each expert's rows
// padded to whole BM blocks with token = T; expert_ids per block; num_valid[0] = padded rows) as a
// counting sort in three launches: per-workgroup expert histograms into a global count, one workgroup
// for the block offsets and padding, then a scatter that reserves each workgroup's range per expert.
// Rows of an expert come in no particular order: gate/up and down are per row and the reduce gathers
// by (token, slot), so no result depends on it.
// =============================================================================================
constexpr int kSortThreads = 256;
constexpr int kSortPerThread = 16;  // routes a thread handles in the count and scatter passes
constexpr int kSortMaxE = 1024;

__global__ __launch_bounds__(kSortThreads) void sort_count_kernel(
    const int* __restrict__ topk_ids, int n, int E, int* __restrict__ count) {
  __shared__ int h[kSortMaxE];
  for (int e = threadIdx.x; e < E; e += kSortThreads)
    h[e] = 0;
  __syncthreads();
  const int base = blockIdx.x * kSortThreads * kSortPerThread;
#pragma unroll 4
  for (int k = 0; k < kSortPerThread; ++k) {
    const int i = base + k * kSortThreads + threadIdx.x;
    if (i < n) {
      const int e = topk_ids[i];
      if (e >= 0 && e < E) atomicAdd(&h[e], 1);
    }
  }
  __syncthreads();
  for (int e = threadIdx.x; e < E; e += kSortThreads)
    if (h[e]) atomicAdd(&count[e], h[e]);
}

// One workgroup of 1024: count -> first row per expert (cursor), expert_ids, padding rows, num_valid.
__global__ __launch_bounds__(1024) void sort_offsets_kernel(
    int* __restrict__ count, int E, int T, int topk, int bm, int* __restrict__ sorted_ids, int* __restrict__ expert_ids,
    int* __restrict__ num_valid) {
  __shared__ int scan[1024];
  const int t = threadIdx.x;
  const int c = t < E ? count[t] : 0;
  const int nb = (c + bm - 1) / bm;
  scan[t] = nb;
  __syncthreads();
  for (int o = 1; o < 1024; o <<= 1) {
    const int v = t >= o ? scan[t - o] : 0;
    __syncthreads();
    scan[t] += v;
    __syncthreads();
  }
  const int b0 = scan[t] - nb;
  for (int b = 0; b < nb; ++b)
    expert_ids[b0 + b] = t;
  for (int r = b0 * bm + c; r < (b0 + nb) * bm; ++r)
    sorted_ids[r] = (topk << 24) | T;
  if (t < E) count[t] = b0 * bm;  // becomes the expert's write cursor
  if (t == 1023) {
    num_valid[0] = scan[t] * bm;
    num_valid[1] = T;
  }
}

__global__ __launch_bounds__(kSortThreads) void sort_scatter_kernel(
    const int* __restrict__ topk_ids, int n, int topk, int E, int* __restrict__ cursor, int* __restrict__ sorted_ids) {
  __shared__ int h[kSortMaxE];
  for (int e = threadIdx.x; e < E; e += kSortThreads)
    h[e] = 0;
  __syncthreads();
  const int base = blockIdx.x * kSortThreads * kSortPerThread;
  int ex[kSortPerThread], rk[kSortPerThread];
#pragma unroll
  for (int k = 0; k < kSortPerThread; ++k) {
    const int i = base + k * kSortThreads + threadIdx.x;
    ex[k] = i < n ? topk_ids[i] : -1;
    rk[k] = (ex[k] >= 0 && ex[k] < E) ? atomicAdd(&h[ex[k]], 1) : 0;
  }
  __syncthreads();
  // reserve this workgroup's rows of each expert; h becomes the range start
  for (int e = threadIdx.x; e < E; e += kSortThreads)
    if (h[e]) h[e] = atomicAdd(&cursor[e], h[e]);
  __syncthreads();
#pragma unroll
  for (int k = 0; k < kSortPerThread; ++k) {
    const int i = base + k * kSortThreads + threadIdx.x;
    if (ex[k] >= 0 && ex[k] < E) {
      const int tok = i / topk;
      sorted_ids[h[ex[k]] + rk[k]] = ((i - tok * topk) << 24) | tok;
    }
  }
}

// =============================================================================================
// A4W4 gate/up & down_ws: MXFP4 activations x MXFP4 weights on the exact same AITER
// shuffle_weight_a16w4 GU-interleaved weights as A8W4 (so decode keeps A8W4 while prefill runs
// 2x MFMA throughput and 2x smaller activation/inter memory traffic).
// =============================================================================================
// Bank-conflict-free LDS offset of 16-byte chunk c (0..3) of row r in a 64-byte-per-row FP4 slab
// for gateup_a4w4: XORing c with (r & 3) ^ ((r >> 2) & 3) is 1-way conflict-free on both 32-bank
// and gfx950 64-bank LDS across all 16 rows of a ds_read_b128 phase.
SGL_DEVICE int gateup_fp4_off(int r, int c) {
  return r * 64 + ((c ^ (r & 3) ^ ((r >> 2) & 3)) << 4);
}

template <int BM, int NW, int NT>
struct GateUpA4Cfg {
  static_assert(BM % 16 == 0, "whole 16-row tiles");
  static_assert((NW * NT) % 2 == 0 && (NT == 1 || NT % 2 == 0),
                "whole 32-column quant groups across workgroup");
  static constexpr int NTHR = NW * 64;
  static constexpr int RT = BM / 16;
  static constexpr int BN = NW * NT * 16;
  static constexpr int kRowBytes = kKStep / 2;            // 64 bytes = 128 FP4 values per k-step
  static constexpr int SLAB_BYTES = BM * kRowBytes;       // [BM][64]
  static constexpr int A_WLOADS = SLAB_BYTES / 1024;      // 1 KB = 16 rows x 64 B per wave DMA
  static constexpr int WLOADS_PER_WAVE = (A_WLOADS + NW - 1) / NW;
  static constexpr int EP_CHUNKS = BM * (BN / 32);        // 16-byte output chunks (BN/2 / 16 == BN/32)
  static constexpr int EP_ITERS = (EP_CHUNKS + NTHR - 1) / NTHR;
  static_assert(SLAB_BYTES % 1024 == 0, "whole 1 KB wave DMA loads");
  static_assert(BN == 128, "epilogue assumes 128-col (64 B/row, 4 scales/row) workgroup tile");
};

// On HIP/AMDGPU, the 2nd arg of __launch_bounds__ is min waves per EU (SIMD), not blocks per CU:
// MIN_BLKS workgroups of NW waves across 4 SIMDs/CU need (MIN_BLKS * NW + 3) / 4 waves per SIMD.
template <int BM, int NW, int NT, int MIN_BLKS = 2>
__global__ __launch_bounds__(NW * 64, (MIN_BLKS * NW + 3) / 4) void gateup_a4w4_kernel(const GateUpParams p) {
  using C = GateUpA4Cfg<BM, NW, NT>;
  constexpr int RT = C::RT;

  const int tid = threadIdx.x, lane = tid & 63, wave = (int)to_sgpr((u32)tid >> 6);
  const int lrow = lane & 15, lgrp = lane >> 4;
  const int nblk_n = p.I / C::BN;
  const int live_m = (int)to_sgpr((u32)min((p.num_valid[0] + BM - 1) / BM, p.max_blocks));
  const int lin = (int)to_sgpr((u32)xcd_linear(live_m * nblk_n));
  if (lin < 0) return;
  const int pid_m = lin / nblk_n;
  const int pid_n = lin - pid_m * nblk_n;
  const int expert = (int)to_sgpr((u32)p.expert_ids[pid_m]);
  if (expert < 0 || expert >= p.E) return;

  const int KS = p.K / kKStep;
  const int k_bytes = p.K / 2;
  extern __shared__ __attribute__((aligned(16))) uint8_t lds[];
  uint8_t* a_lds = lds;                                          // [2][BM][64]
  u32* as_lds = reinterpret_cast<u32*>(lds + 2 * C::SLAB_BYTES);  // [KS/4][BM][4]

  // Direct buffer-to-LDS DMA for A: wave load rg covers 16 rows x 64 B = 1 KB, lane l lands at
  // rg * 1024 + l * 16 = row * 64 + (l & 3) * 16, so it fetches chunk (l & 3) ^ (row & 3) ^ ((row >> 2) & 3).
  const u32 lds_base = to_sgpr((u32)(uintptr_t)(__attribute__((address_space(3))) uint8_t*)lds);
  u32 st_voff[C::WLOADS_PER_WAVE];
  u32 st_dst0[C::WLOADS_PER_WAVE];
#pragma unroll
  for (int i = 0; i < C::WLOADS_PER_WAVE; ++i) {
    const int rg = wave + i * NW;
    st_dst0[i] = to_sgpr(lds_base + (u32)(rg * 1024));
    if (C::A_WLOADS % NW != 0 && rg >= C::A_WLOADS) {
      st_voff[i] = kOffDrop;
      continue;
    }
    const int row = rg * 16 + (lane >> 2);
    const int cc = (lane & 3) ^ (row & 3) ^ ((row >> 2) & 3);
    const int tok = p.sorted_ids[pid_m * BM + row] & 0xFFFFFF;
    st_voff[i] = tok < p.T ? (u32)tok * (u32)k_bytes + (u32)(cc * 16) : kOffDrop;
  }

  const auto a_rsrc = make_rsrc(p.a, (uint64_t)p.T * k_bytes);
  const uint64_t w_bytes = (uint64_t)2 * p.I * k_bytes;
  const uint64_t ws_bytes = (uint64_t)2 * p.I * (p.K / 32);
  const auto w_rsrc = make_rsrc(p.w + (size_t)expert * w_bytes, w_bytes);
  const auto ws_rsrc = make_rsrc(p.w_scale + (size_t)expert * ws_bytes, ws_bytes);

  const int ntile0 = pid_n * (C::BN / 16) + wave * NT;
  u32 b_soff[NT][2], s_soff[NT];
#pragma unroll
  for (int t = 0; t < NT; ++t) {
#pragma unroll
    for (int gu = 0; gu < 2; ++gu)
      b_soff[t][gu] = to_sgpr((u32)(((ntile0 + t) * 2 + gu) * KS) * kTileBytes);
    s_soff[t] = to_sgpr((u32)((ntile0 + t) * (KS / 2)) * 256);
  }
  const u32 b_voff = (u32)(lane * 16);
  const u32 s_voff = (u32)(lane * 4);

  u32x4 b_ring[2][NT][2];
  u32 s_ring[2][NT];

  auto issue_a = [&](int slot, int slab) {
    const u32 cur = to_sgpr((u32)slab * C::kRowBytes);
#pragma unroll
    for (int i = 0; i < C::WLOADS_PER_WAVE; ++i) {
      const int rg = wave + i * NW;
      if (C::A_WLOADS % NW != 0 && rg >= C::A_WLOADS) break;
      const u32 dst = st_dst0[i] + (u32)(slot * C::SLAB_BYTES);
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, %3 offen lds"  // codespell:ignore offen
                   ::"v"(st_voff[i]),
                   "s"(dst),
                   "s"(a_rsrc),
                   "s"(cur)
                   : "memory");
    }
  };
  auto issue_b = [&](int slot, int slab) {
    const u32 bcur = to_sgpr((u32)slab * kTileBytes);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      b_ring[slot][t][0] = ld_b128(w_rsrc, b_voff, b_soff[t][0] + bcur);
      b_ring[slot][t][1] = ld_b128(w_rsrc, b_voff, b_soff[t][1] + bcur);
    }
  };
  auto issue_s = [&](int sslot, int slab) {
    const u32 scur = to_sgpr((u32)(slab >> 1) * 256);
#pragma unroll
    for (int t = 0; t < NT; ++t)
      s_ring[sslot][t] = ld_b32(ws_rsrc, s_voff, s_soff[t] + scur);
  };
  auto wait_slot = [&](auto bslot_tag, auto sslot_tag, auto wait_s_tag) {
    constexpr int BS = decltype(bslot_tag)::value;
    constexpr int SS = decltype(sslot_tag)::value;
    constexpr bool WS = decltype(wait_s_tag)::value;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      guard<0>(b_ring[BS][t][0]);
      guard<0>(b_ring[BS][t][1]);
      if constexpr (WS) guard<0>(s_ring[SS][t]);
    }
  };

  // Overlap cold prologue A/W/WS HBM fetches with staging a_scale into LDS.
  issue_a(0, 0);
  issue_b(0, 0);
  issue_s(0, 0);
  {
    const int ngrp = KS / 4;
    for (int idx = tid; idx < ngrp * BM; idx += C::NTHR) {
      const int q = idx / BM, row = idx - q * BM;
      const int tok = p.sorted_ids[pid_m * BM + row] & 0xFFFFFF;
      u32x4 d = {0, 0, 0, 0};
      if (tok < p.T) d = *reinterpret_cast<const u32x4*>(p.a_scale + (size_t)tok * (p.K / 32) + q * 16);
      u32x4 o;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        o[j] = ((d[0] >> (8 * j)) & 0xFF) | (((d[1] >> (8 * j)) & 0xFF) << 8) | (((d[2] >> (8 * j)) & 0xFF) << 16) |
               (((d[3] >> (8 * j)) & 0xFF) << 24);
      *reinterpret_cast<u32x4*>(as_lds + (q * BM + row) * 4) = o;
    }
  }

  f32x4 acc[RT][NT][2];
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int t = 0; t < NT; ++t)
      acc[r][t][0] = acc[r][t][1] = (f32x4){0.f, 0.f, 0.f, 0.f};

  wait_slot(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, std::true_type{});
  lds_barrier();

  u32 asc[RT];
  auto body = [&](auto slot_tag, auto q_tag, int s, bool has_next) {
    constexpr int S = decltype(slot_tag)::value;
    constexpr int Q = decltype(q_tag)::value;
    constexpr int SS = (Q >> 1) & 1;
    constexpr bool NEXT_LOADS_S = (Q & 1) == 1;
    if (has_next) {
      issue_a(S ^ 1, s + 1);
      issue_b(S ^ 1, s + 1);
      if constexpr (NEXT_LOADS_S) issue_s(SS ^ 1, s + 1);
    }
    __builtin_amdgcn_sched_barrier(0);
    if constexpr (Q == 0) {
#pragma unroll
      for (int r = 0; r < RT; ++r)
        asc[r] = as_lds[((s >> 2) * BM + r * 16 + lrow) * 4 + lgrp];
    }
    const uint8_t* slab = a_lds + S * C::SLAB_BYTES;
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      const int row = r * 16 + lrow;
      const u32x4 av = *reinterpret_cast<const u32x4*>(slab + gateup_fp4_off(row, lgrp));
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        acc[r][t][0] = mfma_a4w4<S * 2 + 0, Q>(b_ring[S][t][0], av, acc[r][t][0], s_ring[SS][t], asc[r]);
        acc[r][t][1] = mfma_a4w4<S * 2 + 1, Q>(b_ring[S][t][1], av, acc[r][t][1], s_ring[SS][t], asc[r]);
      }
    }
    if (has_next) {
      __builtin_amdgcn_sched_barrier(0);
      wait_slot(
          std::integral_constant<int, S ^ 1>{},
          std::integral_constant<int, NEXT_LOADS_S ? (SS ^ 1) : SS>{},
          std::bool_constant<NEXT_LOADS_S>{});
      lds_barrier();
    }
  };

  for (int s = 0; s < KS; s += 4) {
    body(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, s, true);
    body(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, s + 1, true);
    body(std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{}, s + 2, true);
    body(std::integral_constant<int, 1>{}, std::integral_constant<int, 3>{}, s + 3, s + 4 < KS);
  }
  lds_barrier();  // all waves finished reading a_lds[1]; reuse dead a_lds for epilogue transpose

  // Epilogue: SiTUv2 -> hardware MXFP4 per 32 inter columns, transposed through dead LDS into
  // coalesced 16B b128 stores for inter [max_sorted, I/2] and coalesced b32 stores for inter_scale.
  // Re-derive lane/lrow/lgrp from tid here so LLVM doesn't keep extra copies live across the K-loop.
  const int ep_tid = tid;
  const int ep_lrow = ep_tid & 15;
  const int ep_lgrp = (ep_tid >> 4) & 3;
  uint8_t* ep_lds = lds;                  // [BM][64] (SLAB_BYTES)
  uint8_t* sc_lds = lds + C::SLAB_BYTES;  // [BM][4]
  const int i_bytes = p.I / 2;
  const auto i_rsrc = make_rsrc(p.inter, (uint64_t)live_m * BM * i_bytes);
  const auto is_rsrc = make_rsrc(p.inter_scale, (uint64_t)live_m * BM * (p.I / 32));

  if constexpr (NT == 1) {
    float* amax_lds = reinterpret_cast<float*>(lds + C::SLAB_BYTES + BM * 4);  // [BM][NW]
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      const int row = r * 16 + ep_lrow;
      float amax = 0.f;
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        const float hv = situ_v2(acc[r][0][0][v], acc[r][0][1][v], p.beta, p.inv_beta, p.lbeta, p.inv_lbeta);
        acc[r][0][0][v] = hv;
        amax = __builtin_fmaxf(amax, __builtin_fabsf(hv));
      }
      amax = __builtin_fmaxf(amax, __shfl_xor(amax, 16));
      amax = __builtin_fmaxf(amax, __shfl_xor(amax, 32));
      if (ep_lgrp == 0) amax_lds[row * NW + wave] = amax;
    }
    lds_barrier();
    const int ch = wave >> 1;
    const int sub = (wave & 1) * 8 + 2 * ep_lgrp;
    const int w_even = wave & ~1;
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      const int row = r * 16 + ep_lrow;
      const float amax = __builtin_fmaxf(amax_lds[row * NW + w_even], amax_lds[row * NW + w_even + 1]);
      const u32 code = e8m0_ceil(__builtin_fmaxf(amax, 1e-10f) * (1.0f / 6.0f));
      const float scale_f32 = __builtin_bit_cast(float, code << 23);
      u32 q = 0;
      q = __builtin_amdgcn_cvt_scalef32_pk_fp4_f32(q, acc[r][0][0][0], acc[r][0][0][1], scale_f32, 0);
      q = __builtin_amdgcn_cvt_scalef32_pk_fp4_f32(q, acc[r][0][0][2], acc[r][0][0][3], scale_f32, 1);
      *reinterpret_cast<uint16_t*>(ep_lds + gateup_fp4_off(row, ch) + sub) = static_cast<uint16_t>(q);
      if (ep_lgrp == 0 && (wave & 1) == 0) sc_lds[row * 4 + ch] = static_cast<uint8_t>(code);
    }
  } else {
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      const int row = r * 16 + ep_lrow;
#pragma unroll
      for (int g = 0; g < NT / 2; ++g) {
        float h[8];
#pragma unroll
        for (int tt = 0; tt < 2; ++tt)
#pragma unroll
          for (int v = 0; v < 4; ++v)
            h[tt * 4 + v] =
                situ_v2(acc[r][2 * g + tt][0][v], acc[r][2 * g + tt][1][v], p.beta, p.inv_beta, p.lbeta, p.inv_lbeta);
        float amax = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i)
          amax = __builtin_fmaxf(amax, __builtin_fabsf(h[i]));
        amax = __builtin_fmaxf(amax, __shfl_xor(amax, 16));
        amax = __builtin_fmaxf(amax, __shfl_xor(amax, 32));
        const u32 code = e8m0_ceil(__builtin_fmaxf(amax, 1e-10f) * (1.0f / 6.0f));
        const float scale_f32 = __builtin_bit_cast(float, code << 23);
        const int ch = (wave * NT + 2 * g) >> 1;
#pragma unroll
        for (int tt = 0; tt < 2; ++tt) {
          u32 q = 0;
          q = __builtin_amdgcn_cvt_scalef32_pk_fp4_f32(q, h[tt * 4 + 0], h[tt * 4 + 1], scale_f32, 0);
          q = __builtin_amdgcn_cvt_scalef32_pk_fp4_f32(q, h[tt * 4 + 2], h[tt * 4 + 3], scale_f32, 1);
          *reinterpret_cast<uint16_t*>(ep_lds + gateup_fp4_off(row, ch) + tt * 8 + 2 * ep_lgrp) =
              static_cast<uint16_t>(q);
        }
        if (ep_lgrp == 0) sc_lds[row * 4 + ch] = static_cast<uint8_t>(code);
      }
    }
  }
  lds_barrier();

#pragma unroll
  for (int k = 0; k < C::EP_ITERS; ++k) {
    const int idx = ep_tid + k * C::NTHR;
    if (C::EP_CHUNKS % C::NTHR == 0 || idx < C::EP_CHUNKS) {
      const int row = idx >> 2;
      const int ch = idx & 3;
      const u32x4 v = *reinterpret_cast<const u32x4*>(ep_lds + gateup_fp4_off(row, ch));
      const u32 prow = (u32)(pid_m * BM + row);
      __builtin_amdgcn_raw_buffer_store_b128(
          v, i_rsrc, prow * (u32)i_bytes + (u32)(pid_n * (C::BN / 2) + ch * 16), 0, 0);
    }
  }
  if (ep_tid < BM) {
    const u32 sc4 = *reinterpret_cast<const u32*>(sc_lds + ep_tid * 4);
    const u32 prow = (u32)(pid_m * BM + ep_tid);
    st_b32(is_rsrc, sc4, prow * (u32)(p.I / 32) + (u32)(pid_n * 4));
  }
}

template <int BM, int NW, int KS>
struct DownWsA4Cfg {
  static constexpr int NTHR = NW * 64;
  static constexpr int RT = BM / 16;
  static constexpr int NTILE = 4;
  static constexpr int BN = NW * NTILE * 16;
  static constexpr int K1 = (KS + 1) / 2;
  static constexpr int kRowBytes = kKStep / 2;         // 64 bytes per k-step (128 FP4 values)
  static constexpr int A_BYTES = BM * KS * kRowBytes;  // [KS][BM][64]
  static constexpr int A_WLOADS = A_BYTES / 1024;      // 1 KB = 16 rows x 64 B per wave load
  static constexpr int WLOADS_PER_WAVE = (A_WLOADS + NW - 1) / NW;
  // + scale dwords (BM*16) + y row byte offsets (BM*4)
  static constexpr int SLOT_BYTES = A_BYTES + BM * 16 + BM * 4;
  // epilogue staging: each wave transposes one [16][NTILE*16] bf16 tile through LDS for coalesced 16B stores
  static constexpr int LDS_BYTES = 2 * SLOT_BYTES + NW * 16 * NTILE * 16 * 2;
  static constexpr int STORES = RT * 2;
  static_assert(BM % 16 == 0 && BM <= NTHR, "whole 16-row wave loads, one thread a row");
};

// Coalesced A4W4 down_ws: writes coalesced non-temporal 16B bf16 rows to y [N/512][rows][512]
// and records pos[tok * topk + slot] for the fp32 reduce_kernel.
template <int BM, int NW, int KS>
__global__ __launch_bounds__(NW * 64, (BM <= 64 ? 4 : 2)) void down_ws_a4w4_kernel(const DownParams p) {
  using C = DownWsA4Cfg<BM, NW, KS>;
  constexpr int RT = C::RT, NTILE = C::NTILE, K1 = C::K1;

  const int tid = threadIdx.x, lane = tid & 63, wave = (int)to_sgpr((u32)tid >> 6);
  const int lrow = lane & 15, lgrp = lane >> 4;
  const int nchunk = p.N / C::BN;
  const int lin = xcd_linear(min(p.items[0].x, p.max_items) * nchunk);
  if (lin < 0) return;
  const int item = lin / nchunk, chunk = lin - item * nchunk;
  const int live_m = min((p.num_valid[0] + BM - 1) / BM, p.max_blocks);
  const int4 work = p.items[1 + item];
  const int expert = (int)to_sgpr((u32)work.x);
  const int blk_lo = (int)to_sgpr((u32)work.y), blk_hi = min((int)to_sgpr((u32)work.z), live_m);
  if (blk_lo >= blk_hi) return;

  extern __shared__ __attribute__((aligned(16))) uint8_t lds[];

  const int i_bytes = p.I / 2;
  const uint64_t w_bytes = (uint64_t)p.N * i_bytes;
  const int ks_pad = ((p.I / 32) + 7) / 8 * 8;
  const uint64_t ws_bytes = (uint64_t)p.N * ks_pad;
  const auto w_rsrc = make_rsrc(p.w + (size_t)expert * w_bytes, w_bytes);
  const auto ws_rsrc = make_rsrc(p.w_scale + (size_t)expert * ws_bytes, ws_bytes);
  const int tile0 = chunk * (C::BN / 16) + wave * NTILE;
  const u32 k1_stride = (u32)(ks_pad / 8);
  u32x4 b[NTILE][KS];
  u32 sc[NTILE / 2][K1];
#pragma unroll
  for (int t = 0; t < NTILE; ++t)
#pragma unroll
    for (int s = 0; s < KS; ++s)
      b[t][s] = __builtin_bit_cast(
          u32x4,
          __builtin_amdgcn_raw_buffer_load_b128(w_rsrc, (u32)(((tile0 + t) * KS + s) * kTileBytes + lane * 16), 0, 0));
#pragma unroll
  for (int q = 0; q < NTILE / 2; ++q)
#pragma unroll
    for (int k1 = 0; k1 < K1; ++k1)
      sc[q][k1] = __builtin_amdgcn_raw_buffer_load_b32(
          ws_rsrc, (((u32)(tile0 / 2 + q) * k1_stride + k1) * 64 + lane) * 4, 0, 0);

  const auto a_rsrc = make_rsrc(p.inter, (uint64_t)live_m * BM * i_bytes);
  const auto as_rsrc = make_rsrc(p.inter_scale, (uint64_t)live_m * BM * (p.I / 32));
  const uint64_t y_chunk_bytes = (uint64_t)p.y_rows * (uint64_t)C::BN * 2u;
  const auto y_rsrc = make_rsrc(p.y + (size_t)chunk * (size_t)p.y_rows * (size_t)C::BN, y_chunk_bytes);

  u32 st_sc[KS];
  int st_sid = 0;
  const u32 lds_base = (u32)(uintptr_t)(__attribute__((address_space(3))) uint8_t*)lds;
  auto load_block = [&](int blk, int slot) {
#pragma unroll
    for (int i = 0; i < C::WLOADS_PER_WAVE; ++i) {
      const int g = wave + i * NW;
      if (C::A_WLOADS % NW != 0 && g >= C::A_WLOADS) break;
      const int s = g / (BM / 16), rg = g - s * (BM / 16);
      const int row = rg * 16 + (lane >> 2);
      const int cc = (lane & 3) ^ (row & 3) ^ ((row >> 2) & 1);
      const u32 off = (u32)(blk * BM + row) * (u32)i_bytes + (u32)(s * C::kRowBytes + cc * 16);
      const u32 dst = to_sgpr(lds_base + (u32)(slot * C::SLOT_BYTES + s * BM * C::kRowBytes + rg * 1024));
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, 0 offen lds"  // codespell:ignore offen
                   ::"v"(off),
                   "s"(dst),
                   "s"(a_rsrc)
                   : "memory", "m0");
    }
    if (tid < BM) {
      const int prow = blk * BM + tid;
#pragma unroll
      for (int i = 0; i < KS; ++i)
        st_sc[i] = __builtin_amdgcn_raw_buffer_load_b32(as_rsrc, (u32)prow * (u32)(p.I / 32) + 4 * i, 0, 0);
      st_sid = p.sorted_ids[prow];
    }
  };
  auto stage_block = [&](int slot, int blk) {
    uint8_t* base = lds + slot * C::SLOT_BYTES;
    if (tid < BM) {
      u32x4 o;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        u32 v = 0;
#pragma unroll
        for (int i = 0; i < KS; ++i)
          v |= ((st_sc[i] >> (8 * j)) & 0xFF) << (8 * i);
        o[j] = v;
      }
      *reinterpret_cast<u32x4*>(base + C::A_BYTES + tid * 16) = o;
      const int tok = st_sid & 0xFFFFFF, topk_slot = (int)((u32)st_sid >> 24);
      const int prow = blk * BM + tid;
      const u32 yoff = (u32)prow * (u32)C::BN * 2u;
      *reinterpret_cast<u32*>(base + C::A_BYTES + BM * 16 + tid * 4) = tok < p.T ? yoff : kOffDrop;
      if (chunk == 0 && tok < p.T) p.pos[tok * p.topk + topk_slot] = prow;
    }
  };
  auto compute_block = [&](int slot) {
    const uint8_t* base = lds + slot * C::SLOT_BYTES;
    uint8_t* xs = lds + 2 * C::SLOT_BYTES + wave * (16 * NTILE * 16 * 2);
#pragma unroll
    for (int r = 0; r < RT; ++r) {
      const int row = r * 16 + lrow;
      const u32 asc = *reinterpret_cast<const u32*>(base + C::A_BYTES + row * 16 + lgrp * 4);
      f32x4 acc[NTILE];
#pragma unroll
      for (int t = 0; t < NTILE; ++t)
        acc[t] = (f32x4){0.f, 0.f, 0.f, 0.f};
      auto kstep = [&](auto s_tag) {
        constexpr int s = decltype(s_tag)::value;
        const u32x4 av = *reinterpret_cast<const u32x4*>(base + s * BM * C::kRowBytes + a_slab_off_fp4(row, lgrp));
#pragma unroll
        for (int t = 0; t < NTILE; ++t)
          acc[t] = (t & 1) ? mfma_a4w4<(s & 1) * 2 + 1, s>(b[t][s], av, acc[t], sc[t >> 1][s >> 1], asc)
                           : mfma_a4w4<(s & 1) * 2 + 0, s>(b[t][s], av, acc[t], sc[t >> 1][s >> 1], asc);
      };
      [&]<int... Ss>(std::integer_sequence<int, Ss...>) {
        (kstep(std::integral_constant<int, Ss>{}), ...);
      }(std::make_integer_sequence<int, KS>{});
#pragma unroll
      for (int t = 0; t < NTILE; ++t) {
        const u32x2 v = {bf16x2_rne(acc[t][0], acc[t][1]), bf16x2_rne(acc[t][2], acc[t][3])};
        const int ch = t * 2 + (lgrp >> 1);
        *reinterpret_cast<u32x2*>(xs + lrow * 128 + ((ch ^ (lrow & 7)) << 4) + (lgrp & 1) * 8) = v;
      }
      __builtin_amdgcn_wave_barrier();
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int c = k * 64 + lane, rr = c >> 3, cc = c & 7;
        const u32x4 v = *reinterpret_cast<const u32x4*>(xs + rr * 128 + ((cc ^ (rr & 7)) << 4));
        const u32 yr = *reinterpret_cast<const u32*>(base + C::A_BYTES + BM * 16 + (r * 16 + rr) * 4);
        const u32 off = yr == kOffDrop ? kOffDrop : yr + (u32)(wave * NTILE * 16 + cc * 8) * 2u;
        // aux 2 = nt on gfx950: write-once y does not evict W2/inter from L2
        __builtin_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(u32x4, v), y_rsrc, off, 0, 2);
      }
      __builtin_amdgcn_wave_barrier();
    }
  };

  load_block(blk_lo, 0);
  __builtin_amdgcn_s_waitcnt(0x0F70);
  stage_block(0, blk_lo);
  __syncthreads();
  for (int blk = blk_lo; blk < blk_hi; ++blk) {
    const int slot = (blk - blk_lo) & 1;
    const bool more = blk + 1 < blk_hi;
    if (more) load_block(blk + 1, slot ^ 1);
    compute_block(slot);
    if (more) {
      stage_block(slot ^ 1, blk + 1);
      wait_vmcnt<C::STORES>();
    }
    __syncthreads();
  }
}

// Compact-y A4W4 down_ws: quantizes each wave's 64-col output tile to per-64-col int8 + bf16 scale,
// transposes all 8 waves through an 8 KB shared [16][512] LDS buffer so each wave issues one
// 128B-aligned full-cache-line non-temporal b128 store (2 rows x 512 B = 8 cache lines), and
// flushes per-row bf16 scales coalesced at block end. Cuts y HBM R+W traffic and VRAM by ~50%
// (unlike hardware pk_add_bf16/f32 atomics, which saturate MI355X's 340 G-ops/s TCC atomic ALU
// ceiling at ~1.4-2.9 ms for M=16384).
template <int BM, int NW, int KS>
struct DownWsA4I8Cfg {
  using Base = DownWsA4Cfg<BM, NW, KS>;
  static constexpr int NTHR = Base::NTHR;
  static constexpr int RT = Base::RT;
  static constexpr int NTILE = Base::NTILE;
  static constexpr int BN = Base::BN;
  static constexpr int K1 = Base::K1;
  static constexpr int kRowBytes = Base::kRowBytes;
  static constexpr int A_BYTES = Base::A_BYTES;
  static constexpr int A_WLOADS = Base::A_WLOADS;
  static constexpr int WLOADS_PER_WAVE = Base::WLOADS_PER_WAVE;
  static constexpr int SLOT_BYTES = Base::SLOT_BYTES;
  // Shared [16][512] int8 transpose buffer (8 KB) + [BM][8] bf16 scale staging (<= 2 KB).
  // Double-buffer xs (2 x 8 KB = 16 KB) whenever RT > 1 and total LDS fits inside the 80 KB
  // 2-WG/CU bucket on gfx950's 160 KB LDS (e.g. BM=128 KS=3 -> 71 KB <= 80 KB), cutting
  // lds_barrier() calls per block in half (16 -> 8 at BM=128).
  static constexpr int XPOSE_BYTES = 16 * BN;
  static constexpr int SCALE_BYTES = BM * NW * 2;
  static constexpr bool DOUBLE_XPOSE =
      (RT > 1) && (2 * SLOT_BYTES + 2 * XPOSE_BYTES + SCALE_BYTES <= 81920);
  static constexpr int XPOSE_TOTAL_BYTES = DOUBLE_XPOSE ? 2 * XPOSE_BYTES : XPOSE_BYTES;
  static constexpr int LDS_BYTES = 2 * SLOT_BYTES + XPOSE_TOTAL_BYTES + SCALE_BYTES;
  // Waves with tid >= BM issue exactly RT stores; using RT keeps wait_vmcnt safe for every wave.
  static constexpr int STORES = RT;
};

template <int BM, int NW, int KS>
__global__ __launch_bounds__(NW * 64, ((BM <= 64 || KS == 3) ? 4 : 1)) void down_ws_a4w4_i8_kernel(const DownParams p) {
  using C = DownWsA4I8Cfg<BM, NW, KS>;
  constexpr int RT = C::RT, NTILE = C::NTILE, K1 = C::K1;

  const int tid = threadIdx.x, lane = tid & 63, wave = (int)to_sgpr((u32)tid >> 6);
  const int lrow = lane & 15, lgrp = lane >> 4;
  const int nchunk = p.N / C::BN;
  const int lin = xcd_linear(min(p.items[0].x, p.max_items) * nchunk);
  if (lin < 0) return;
  const int item = lin / nchunk, chunk = lin - item * nchunk;
  const int live_m = min((p.num_valid[0] + BM - 1) / BM, p.max_blocks);
  const int4 work = p.items[1 + item];
  const int expert = (int)to_sgpr((u32)work.x);
  const int blk_lo = (int)to_sgpr((u32)work.y), blk_hi = min((int)to_sgpr((u32)work.z), live_m);
  if (blk_lo >= blk_hi) return;

  extern __shared__ __attribute__((aligned(16))) uint8_t lds[];

  const int i_bytes = p.I / 2;
  const uint64_t w_bytes = (uint64_t)p.N * i_bytes;
  const int ks_pad = ((p.I / 32) + 7) / 8 * 8;
  const uint64_t ws_bytes = (uint64_t)p.N * ks_pad;
  const auto w_rsrc = make_rsrc(p.w + (size_t)expert * w_bytes, w_bytes);
  const auto ws_rsrc = make_rsrc(p.w_scale + (size_t)expert * ws_bytes, ws_bytes);
  const int tile0 = chunk * (C::BN / 16) + wave * NTILE;
  const u32 k1_stride = (u32)(ks_pad / 8);
  u32x4 b[NTILE][KS];
  u32 sc[NTILE / 2][K1];
#pragma unroll
  for (int t = 0; t < NTILE; ++t)
#pragma unroll
    for (int s = 0; s < KS; ++s)
      b[t][s] = __builtin_bit_cast(
          u32x4,
          __builtin_amdgcn_raw_buffer_load_b128(w_rsrc, (u32)(((tile0 + t) * KS + s) * kTileBytes + lane * 16), 0, 0));
#pragma unroll
  for (int q = 0; q < NTILE / 2; ++q)
#pragma unroll
    for (int k1 = 0; k1 < K1; ++k1)
      sc[q][k1] = __builtin_amdgcn_raw_buffer_load_b32(
          ws_rsrc, (((u32)(tile0 / 2 + q) * k1_stride + k1) * 64 + lane) * 4, 0, 0);

  const auto a_rsrc = make_rsrc(p.inter, (uint64_t)live_m * BM * i_bytes);
  const auto as_rsrc = make_rsrc(p.inter_scale, (uint64_t)live_m * BM * (p.I / 32));
  const uint64_t y_chunk_bytes = (uint64_t)p.y_rows * (uint64_t)C::BN;
  const uint64_t ys_chunk_bytes = (uint64_t)p.y_rows * (uint64_t)(NW * 2);
  const auto y_rsrc = make_rsrc(p.y_i8 + (size_t)chunk * y_chunk_bytes, y_chunk_bytes);
  const auto ys_rsrc = make_rsrc(reinterpret_cast<uint8_t*>(p.y_sc) + (size_t)chunk * ys_chunk_bytes, ys_chunk_bytes);

  u32 st_sc[KS];
  int st_sid = 0;
  const u32 lds_base = (u32)(uintptr_t)(__attribute__((address_space(3))) uint8_t*)lds;
  auto load_block = [&](int blk, int slot) {
#pragma unroll
    for (int i = 0; i < C::WLOADS_PER_WAVE; ++i) {
      const int g = wave + i * NW;
      if (C::A_WLOADS % NW != 0 && g >= C::A_WLOADS) break;
      const int s = g / (BM / 16), rg = g - s * (BM / 16);
      const int row = rg * 16 + (lane >> 2);
      const int cc = (lane & 3) ^ (row & 3) ^ ((row >> 2) & 1);
      const u32 off = (u32)(blk * BM + row) * (u32)i_bytes + (u32)(s * C::kRowBytes + cc * 16);
      const u32 dst = to_sgpr(lds_base + (u32)(slot * C::SLOT_BYTES + s * BM * C::kRowBytes + rg * 1024));
      asm volatile("s_mov_b32 m0, %1\n\tbuffer_load_dwordx4 %0, %2, 0 offen lds"  // codespell:ignore offen
                   ::"v"(off),
                   "s"(dst),
                   "s"(a_rsrc)
                   : "memory", "m0");
    }
    if (tid < BM) {
      const int prow = blk * BM + tid;
#pragma unroll
      for (int i = 0; i < KS; ++i)
        st_sc[i] = __builtin_amdgcn_raw_buffer_load_b32(as_rsrc, (u32)prow * (u32)(p.I / 32) + 4 * i, 0, 0);
      st_sid = p.sorted_ids[prow];
    }
  };
  auto stage_block = [&](int slot, int blk) {
    uint8_t* base = lds + slot * C::SLOT_BYTES;
    if (tid < BM) {
      u32x4 o;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        u32 v = 0;
#pragma unroll
        for (int i = 0; i < KS; ++i)
          v |= ((st_sc[i] >> (8 * j)) & 0xFF) << (8 * i);
        o[j] = v;
      }
      *reinterpret_cast<u32x4*>(base + C::A_BYTES + tid * 16) = o;
      const int tok = st_sid & 0xFFFFFF, topk_slot = (int)((u32)st_sid >> 24);
      const int prow = blk * BM + tid;
      *reinterpret_cast<u32*>(base + C::A_BYTES + BM * 16 + tid * 4) = tok < p.T ? (u32)prow : kOffDrop;
      if (chunk == 0 && tok < p.T) p.pos[tok * p.topk + topk_slot] = prow;
    }
  };
  auto quant_store_lds = [&](const uint8_t* base, uint8_t* xs, uint16_t* sc_lds, int r) {
    const int row = r * 16 + lrow;
    const u32 asc = *reinterpret_cast<const u32*>(base + C::A_BYTES + row * 16 + lgrp * 4);
    f32x4 acc[NTILE];
#pragma unroll
    for (int t = 0; t < NTILE; ++t)
      acc[t] = (f32x4){0.f, 0.f, 0.f, 0.f};
    auto kstep = [&](auto s_tag) {
      constexpr int s = decltype(s_tag)::value;
      const u32x4 av = *reinterpret_cast<const u32x4*>(base + s * BM * C::kRowBytes + a_slab_off_fp4(row, lgrp));
#pragma unroll
      for (int t = 0; t < NTILE; ++t)
        acc[t] = (t & 1) ? mfma_a4w4<(s & 1) * 2 + 1, s>(b[t][s], av, acc[t], sc[t >> 1][s >> 1], asc)
                         : mfma_a4w4<(s & 1) * 2 + 0, s>(b[t][s], av, acc[t], sc[t >> 1][s >> 1], asc);
    };
    [&]<int... Ss>(std::integer_sequence<int, Ss...>) {
      (kstep(std::integral_constant<int, Ss>{}), ...);
    }(std::make_integer_sequence<int, KS>{});

    float amax = 0.f;
#pragma unroll
    for (int t = 0; t < NTILE; ++t)
#pragma unroll
      for (int i = 0; i < 4; ++i)
        amax = __builtin_fmaxf(amax, __builtin_fabsf(acc[t][i]));
    amax = __builtin_fmaxf(amax, __shfl_xor(amax, 16));
    amax = __builtin_fmaxf(amax, __shfl_xor(amax, 32));
    const float scale = amax * (1.0f / 127.0f);
    const float inv = amax > 0.0f ? (127.0f * __builtin_amdgcn_rcpf(amax)) : 0.0f;
#pragma unroll
    for (int t = 0; t < NTILE; ++t) {
      const u32 q = pack_i8x4(acc[t][0] * inv, acc[t][1] * inv, acc[t][2] * inv, acc[t][3] * inv);
      const int c16 = (wave * 4 + t) ^ (lrow & 7);
      *reinterpret_cast<u32*>(xs + lrow * 512 + (c16 << 4) + lgrp * 4) = q;
    }
    if (lgrp == 0) sc_lds[row * NW + wave] = (uint16_t)(bf16x2_rne(scale, 0.0f) & 0xFFFFu);
  };
  auto compute_block = [&](int slot) {
    const uint8_t* base = lds + slot * C::SLOT_BYTES;
    uint8_t* xs_base = lds + 2 * C::SLOT_BYTES;
    uint16_t* sc_lds = reinterpret_cast<uint16_t*>(xs_base + C::XPOSE_TOTAL_BYTES);
    const int rr = wave * 2 + (lane >> 5);
    const int cc = lane & 31;
    if constexpr (C::DOUBLE_XPOSE && (RT % 2 == 0)) {
      // Unroll row-tiles by 2 across the two 8 KB transpose buffers, halving lds_barrier() calls.
#pragma unroll
      for (int r0 = 0; r0 < RT; r0 += 2) {
        quant_store_lds(base, xs_base, sc_lds, r0);
        quant_store_lds(base, xs_base + C::XPOSE_BYTES, sc_lds, r0 + 1);
        lds_barrier();
#pragma unroll
        for (int dr = 0; dr < 2; ++dr) {
          uint8_t* xs = xs_base + dr * C::XPOSE_BYTES;
          const u32x4 v = *reinterpret_cast<const u32x4*>(xs + rr * 512 + ((cc ^ (rr & 7)) << 4));
          const u32 ridx = *reinterpret_cast<const u32*>(base + C::A_BYTES + BM * 16 + ((r0 + dr) * 16 + rr) * 4);
          const u32 off = ridx == kOffDrop ? kOffDrop : ridx * 512u + (u32)(cc * 16);
          __builtin_amdgcn_raw_buffer_store_b128(v, y_rsrc, off, 0, 2);
        }
        if (r0 + 2 < RT) lds_barrier();
      }
    } else {
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        uint8_t* xs = C::DOUBLE_XPOSE ? (xs_base + (r & 1) * C::XPOSE_BYTES) : xs_base;
        quant_store_lds(base, xs, sc_lds, r);
        lds_barrier();
        // Wave w writes 2 full 512-byte rows (8 full 128B cache lines) non-temporally.
        const u32x4 v = *reinterpret_cast<const u32x4*>(xs + rr * 512 + ((cc ^ (rr & 7)) << 4));
        const u32 ridx = *reinterpret_cast<const u32*>(base + C::A_BYTES + BM * 16 + (r * 16 + rr) * 4);
        const u32 off = ridx == kOffDrop ? kOffDrop : ridx * 512u + (u32)(cc * 16);
        __builtin_amdgcn_raw_buffer_store_b128(v, y_rsrc, off, 0, 2);
        if constexpr (!C::DOUBLE_XPOSE) {
          if (r + 1 < RT) lds_barrier();
        }
      }
    }
    if (tid < BM) {
      const u32 ridx = *reinterpret_cast<const u32*>(base + C::A_BYTES + BM * 16 + tid * 4);
      const u32x4 sv = *reinterpret_cast<const u32x4*>(sc_lds + tid * NW);
      __builtin_amdgcn_raw_buffer_store_b128(sv, ys_rsrc, ridx == kOffDrop ? kOffDrop : ridx * 16u, 0, 2);
    }
  };

  load_block(blk_lo, 0);
  __builtin_amdgcn_s_waitcnt(0x0F70);
  stage_block(0, blk_lo);
  __syncthreads();
  for (int blk = blk_lo; blk < blk_hi; ++blk) {
    const int slot = (blk - blk_lo) & 1;
    const bool more = blk + 1 < blk_hi;
    if (more) load_block(blk + 1, slot ^ 1);
    compute_block(slot);
    if (more) {
      stage_block(slot ^ 1, blk + 1);
      wait_vmcnt<C::STORES>();
    }
    __syncthreads();
  }
}

// Weighted fp32 top-k reduce from compact int8 y [N/512][y_rows][512] + bf16 scales [N/512][y_rows][8].
// Processes 2 tokens per workgroup with 1 wave64 per 512-col chunk (e.g. N=3584 -> 7 waves = 448
// threads, 100% active lanes, wave-uniform chunk -> scalar SRDs with zero waterfall loops).
// Keeps y_sc L2-cached (SC_AUX=0: shared across 4 lanes x 8 groups = 32 lanes per row) and
// double-buffers 8-slot batches (PIPE=true, MIN_WAVES=4) to overlap HBM fetches with v_pk_fma_f32
// (-3.82 ms @ 24K, -2.56 ms @ 16K, -1.14 ms @ 4K on MI355X, bit-exact). For M <= 4096, y_i8 fits
// in MI355X's 256 MB MALL so Y_AUX=0 avoids HBM round-trips.
// When rs_chunk_rows > 0, scatters each token directly into rank-major chunked layout
// [c, rank, local_row, N] (and zero-fills padded rows tok >= T) for zero-copy chunked RS(latent).
template <int TOPK, bool SINGLE_PASS, int MAX_THREADS, int MIN_WAVES, int SC_AUX = 0, int Y_AUX = 2, bool PIPE = true>
__global__ __launch_bounds__(MAX_THREADS, MIN_WAVES) void reduce_i8_kernel(
    const uint8_t* __restrict__ y,
    const uint16_t* __restrict__ y_sc,
    const float* __restrict__ w,
    const int* __restrict__ pos,
    uint16_t* __restrict__ out,
    int T,
    int N,
    long ldo,
    int y_rows,
    int rs_world,
    int rs_rows_per_rank,
    int rs_chunk_rows) {
  constexpr int kBatch = (PIPE && (TOPK % 8 == 0)) ? 8 : ((TOPK % 4 == 0) ? 4 : 1);
  const int tid = threadIdx.x;
  const int lane = tid & 63;
  const int wave = (int)to_sgpr((u32)tid >> 6);
  const int half = lane >> 5;  // 0 -> tok0, 1 -> tok1
  const int c = lane & 31;     // 0..31 -> 16 cols (16 B) each = 512 B per chunk
  const int grp = c >> 2;      // 0..7 -> 64-col bf16 scale index
  const int nchunk = N / 512;

  const int total_toks = rs_chunk_rows > 0 ? (rs_world * rs_rows_per_rank) : T;
  const int tok0 = (int)blockIdx.x * 2;
  const int tok1 = tok0 + 1;
  const int tok = half ? tok1 : tok0;
  if (tok >= total_toks) return;

  int dst_row = tok;
  if (rs_chunk_rows > 0) {
    const int rank = tok / rs_rows_per_rank;
    const int r = tok - rank * rs_rows_per_rank;
    const int rc = r / rs_chunk_rows;
    const int start_c = rc * rs_chunk_rows;
    const int rem = rs_rows_per_rank - start_c;
    const int len_c = rem < rs_chunk_rows ? rem : rs_chunk_rows;
    dst_row = rs_world * start_c + rank * len_c + (r - start_c);
  }

  if (tok >= T) {
    const u32x4 z = {0u, 0u, 0u, 0u};
    if constexpr (SINGLE_PASS) {
      uint16_t* dst = out + (size_t)dst_row * (size_t)ldo + (size_t)wave * 512 + c * 16;
      *reinterpret_cast<u32x4*>(dst) = z;
      *reinterpret_cast<u32x4*>(dst + 8) = z;
    } else {
      const int nwaves = (int)to_sgpr(blockDim.x >> 6);
      for (int chunk = wave; chunk < nchunk; chunk += nwaves) {
        uint16_t* dst = out + (size_t)dst_row * (size_t)ldo + (size_t)chunk * 512 + c * 16;
        *reinterpret_cast<u32x4*>(dst) = z;
        *reinterpret_cast<u32x4*>(dst + 8) = z;
      }
    }
    return;
  }

  const int tok1_safe = tok1 < T ? tok1 : tok0;
  const float* w0_ptr = w + (size_t)tok0 * TOPK;
  const float* w1_ptr = w + (size_t)tok1_safe * TOPK;
  const int* p0_ptr = pos + (size_t)tok0 * TOPK;
  const int* p1_ptr = pos + (size_t)tok1_safe * TOPK;

  const uint64_t y_chunk_bytes = (uint64_t)y_rows * 512u;
  const uint64_t ys_chunk_bytes = (uint64_t)y_rows * 16u;
  const u32 c_off = (u32)(c * 16);
  const u32 g_off = (u32)(grp * 2);

  auto do_chunk = [&](int chunk) {
    const int ch_s = (int)to_sgpr((u32)chunk);
    const auto y_rsrc = make_rsrc(y + (size_t)ch_s * y_chunk_bytes, y_chunk_bytes);
    const auto ys_rsrc =
        make_rsrc(reinterpret_cast<const uint8_t*>(y_sc) + (size_t)ch_s * ys_chunk_bytes, ys_chunk_bytes);
    using f32x2 = float __attribute__((ext_vector_type(2)));
    f32x2 acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      acc[i] = (f32x2){0.f, 0.f};

    auto comp = [&](const u32x4* vv, const uint16_t* scb, const float* wt) {
#pragma unroll
      for (int k = 0; k < kBatch; ++k) {
        const float sc = wt[k] * __builtin_bit_cast(float, ((u32)scb[k]) << 16);
        const f32x2 sc2 = {sc, sc};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const u32 word = vv[k][i];
          const f32x2 lo = {(float)(int32_t)(int8_t)(word), (float)(int32_t)(int8_t)(word >> 8)};
          const f32x2 hi = {(float)(int32_t)(int8_t)(word >> 16), (float)(int32_t)(int8_t)(word >> 24)};
          asm("v_pk_fma_f32 %0, %1, %2, %0" : "+v"(acc[i * 2 + 0]) : "v"(sc2), "v"(lo));
          asm("v_pk_fma_f32 %0, %1, %2, %0" : "+v"(acc[i * 2 + 1]) : "v"(sc2), "v"(hi));
        }
      }
    };

    if constexpr (PIPE && (TOPK % kBatch == 0) && (TOPK / kBatch >= 2)) {
      u32x4 vb[2][kBatch];
      uint16_t sb[2][kBatch];
      float wb[2][kBatch];
      auto issue = [&](int slot, int s0) {
#pragma unroll
        for (int k = 0; k < kBatch; ++k) {
          const u32 r0 = (u32)p0_ptr[s0 + k];
          const u32 r1 = (u32)p1_ptr[s0 + k];
          const float wt0 = w0_ptr[s0 + k];
          const float wt1 = w1_ptr[s0 + k];
          const u32 r = half ? r1 : r0;
          wb[slot][k] = half ? wt1 : wt0;
          vb[slot][k] =
              __builtin_bit_cast(u32x4, __builtin_amdgcn_raw_buffer_load_b128(y_rsrc, r * 512u + c_off, 0, Y_AUX));
          sb[slot][k] = __builtin_amdgcn_raw_buffer_load_b16(ys_rsrc, r * 16u + g_off, 0, SC_AUX);
        }
      };
      constexpr int ITERS = TOPK / kBatch;
      issue(0, 0);
#pragma unroll
      for (int it = 0; it < ITERS; ++it) {
        if (it + 1 < ITERS) issue((it + 1) & 1, (it + 1) * kBatch);
        __builtin_amdgcn_sched_barrier(0);
        comp(vb[it & 1], sb[it & 1], wb[it & 1]);
      }
    } else {
#pragma nounroll
      for (int s0 = 0; s0 < TOPK; s0 += kBatch) {
        u32x4 v[kBatch];
        uint16_t sc_b[kBatch];
        float wt[kBatch];
#pragma unroll
        for (int k = 0; k < kBatch; ++k) {
          const u32 r0 = (u32)p0_ptr[s0 + k];
          const u32 r1 = (u32)p1_ptr[s0 + k];
          const float wt0 = w0_ptr[s0 + k];
          const float wt1 = w1_ptr[s0 + k];
          const u32 r = half ? r1 : r0;
          wt[k] = half ? wt1 : wt0;
          v[k] = __builtin_bit_cast(u32x4, __builtin_amdgcn_raw_buffer_load_b128(y_rsrc, r * 512u + c_off, 0, Y_AUX));
          sc_b[k] = __builtin_amdgcn_raw_buffer_load_b16(ys_rsrc, r * 16u + g_off, 0, SC_AUX);
        }
        comp(v, sc_b, wt);
      }
    }

    const u32x4 o0 = {
        bf16x2_rne(acc[0][0], acc[0][1]),
        bf16x2_rne(acc[1][0], acc[1][1]),
        bf16x2_rne(acc[2][0], acc[2][1]),
        bf16x2_rne(acc[3][0], acc[3][1])};
    const u32x4 o1 = {
        bf16x2_rne(acc[4][0], acc[4][1]),
        bf16x2_rne(acc[5][0], acc[5][1]),
        bf16x2_rne(acc[6][0], acc[6][1]),
        bf16x2_rne(acc[7][0], acc[7][1])};
    uint16_t* dst = out + (size_t)dst_row * (size_t)ldo + (size_t)ch_s * 512 + c * 16;
    *reinterpret_cast<u32x4*>(dst) = o0;
    *reinterpret_cast<u32x4*>(dst + 8) = o1;
  };

  if constexpr (SINGLE_PASS) {
    do_chunk(wave);
  } else {
    const int nwaves = (int)to_sgpr(blockDim.x >> 6);
    for (int chunk = wave; chunk < nchunk; chunk += nwaves)
      do_chunk(chunk);
  }
}

// ---------------------------------------------------------------------------------------------
// Host launchers.
// ---------------------------------------------------------------------------------------------
template <int BM, int NW, int NT>
inline void launch_gateup(const GateUpParams& p, hipStream_t stream) {
  using C = GateUpCfg<BM, NW, NT>;
  const int nblk_n = p.I / C::BN;
  const size_t lds = 2 * C::SLAB_BYTES + (size_t)(p.K / 512) * BM * 16;
  hipLaunchKernelGGL((gateup_kernel<BM, NW, NT>), dim3(p.max_blocks * nblk_n), dim3(C::NTHR), lds, stream, p);
}

template <int BM, int NW, int NT>
inline void launch_gateup_a4w4(const GateUpParams& p, hipStream_t stream) {
  using C = GateUpA4Cfg<BM, NW, NT>;
  const int nblk_n = p.I / C::BN;
  const size_t lds = 2 * C::SLAB_BYTES + (size_t)(p.K / 512) * BM * 16;
  hipLaunchKernelGGL((gateup_a4w4_kernel<BM, NW, NT>), dim3(p.max_blocks * nblk_n), dim3(C::NTHR), lds, stream, p);
}

template <int BM, int NW, int KS>
inline void launch_down_ws(const DownParams& p, hipStream_t stream) {
  using C = DownWsCfg<BM, NW, KS>;
  hipLaunchKernelGGL(
      down_items_kernel,
      dim3(1),
      dim3(1024),
      0,
      stream,
      p.expert_ids,
      p.num_valid,
      BM,
      p.max_blocks,
      p.E,
      p.seg_blocks,
      const_cast<int4*>(p.items));
  hipLaunchKernelGGL(
      (down_ws_kernel<BM, NW, KS>), dim3(p.max_items * (p.N / C::BN)), dim3(C::NTHR), C::LDS_BYTES, stream, p);
}

template <int BM, int NW, int KS>
inline void launch_down_ws_a4w4(const DownParams& p, hipStream_t stream) {
  using C = DownWsA4Cfg<BM, NW, KS>;
  hipLaunchKernelGGL(
      down_items_kernel,
      dim3(1),
      dim3(1024),
      0,
      stream,
      p.expert_ids,
      p.num_valid,
      BM,
      p.max_blocks,
      p.E,
      p.seg_blocks,
      const_cast<int4*>(p.items));
  hipLaunchKernelGGL(
      (down_ws_a4w4_kernel<BM, NW, KS>),
      dim3(p.max_items * (p.N / C::BN)),
      dim3(C::NTHR),
      C::LDS_BYTES,
      stream,
      p);
}

template <int BM, int NW, int KS>
inline void launch_down_ws_a4w4_i8(const DownParams& p, hipStream_t stream) {
  using C = DownWsA4I8Cfg<BM, NW, KS>;
  hipLaunchKernelGGL(
      down_items_adaptive_kernel,
      dim3(1),
      dim3(1024),
      0,
      stream,
      p.expert_ids,
      p.num_valid,
      BM,
      p.max_blocks,
      p.E,
      p.seg_blocks,
      const_cast<int4*>(p.items));
  hipLaunchKernelGGL(
      (down_ws_a4w4_i8_kernel<BM, NW, KS>),
      dim3(p.max_items * (p.N / C::BN)),
      dim3(C::NTHR),
      C::LDS_BYTES,
      stream,
      p);
}

template <int TOPK>
inline void launch_reduce_i8(
    const uint8_t* y,
    const uint16_t* y_sc,
    const float* w,
    const int* pos,
    uint16_t* out,
    int T,
    int N,
    long ldo,
    int y_rows,
    hipStream_t stream,
    int rs_world = 0,
    int rs_rows_per_rank = 0,
    int rs_chunk_rows = 0) {
  const int nchunk = N / 512;
  const int total_toks = rs_chunk_rows > 0 ? (rs_world * rs_rows_per_rank) : T;
  const int grid = (total_toks + 1) / 2;
  if (grid <= 0) return;
  if (nchunk <= 8) {
    if (T <= 4096) {
      hipLaunchKernelGGL(
          (reduce_i8_kernel<TOPK, true, 512, 4, 0, 0, true>),
          dim3(grid),
          dim3(nchunk * 64),
          0,
          stream,
          y,
          y_sc,
          w,
          pos,
          out,
          T,
          N,
          ldo,
          y_rows,
          rs_world,
          rs_rows_per_rank,
          rs_chunk_rows);
    } else {
      hipLaunchKernelGGL(
          (reduce_i8_kernel<TOPK, true, 512, 4, 0, 2, true>),
          dim3(grid),
          dim3(nchunk * 64),
          0,
          stream,
          y,
          y_sc,
          w,
          pos,
          out,
          T,
          N,
          ldo,
          y_rows,
          rs_world,
          rs_rows_per_rank,
          rs_chunk_rows);
    }
  } else if (nchunk <= 16) {
    hipLaunchKernelGGL(
        (reduce_i8_kernel<TOPK, true, 1024, 4, 0, 2, false>),
        dim3(grid),
        dim3(nchunk * 64),
        0,
        stream,
        y,
        y_sc,
        w,
        pos,
        out,
        T,
        N,
        ldo,
        y_rows,
        rs_world,
        rs_rows_per_rank,
        rs_chunk_rows);
  } else {
    hipLaunchKernelGGL(
        (reduce_i8_kernel<TOPK, false, 512, 4, 0, 2, true>),
        dim3(grid),
        dim3(512),
        0,
        stream,
        y,
        y_sc,
        w,
        pos,
        out,
        T,
        N,
        ldo,
        y_rows,
        rs_world,
        rs_rows_per_rank,
        rs_chunk_rows);
  }
}

template <int TOPK>
inline void launch_reduce(
    const uint16_t* y,
    uint64_t y_bytes,
    const float* w,
    const int* pos,
    uint16_t* out,
    int T,
    int N,
    long ldo,
    int chunk_cols,
    int y_rows,
    hipStream_t stream) {
  hipLaunchKernelGGL(
      (reduce_kernel<TOPK>), dim3(T), dim3(256), 0, stream, y, y_bytes, w, pos, out, N, ldo, chunk_cols, y_rows);
}

// =============================================================================================
// Fused 1-Stage A8W4 Decode MoE Kernel (H=3584, I=384, E<=1024, topk=16, BM=16):
//   Eliminates intermediate HBM R+W, 2nd kernel launch, global barrier, and redundant BF16->FP8
//   re-quantization. Single-launch unified S=1 (full waves, 4 waves x NT=6 = 384 cols, KS2=3) +
//   S=3 tail (4 waves x NT=2 = 128 cols, KS2=1, additive over K=384) eliminates 256-CU wave-
//   quantization cliffs. Non-temporal weight loads keep activations & atomic output L2-resident;
//   coalesced bf16lds half-wave 128B cache-line atomics skip all padded rows.
// =============================================================================================
SGL_DEVICE u32x4 ld_b128_nt(__amdgpu_buffer_rsrc_t r, u32 voff, u32 soff) {
  u32x4 v;
  asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen nt"  // codespell:ignore offen
               : "=v"(v)
               : "v"(voff), "s"(r), "s"(soff)
               : "memory");
  return v;
}

SGL_DEVICE u32 ld_b32_nt(__amdgpu_buffer_rsrc_t r, u32 voff, u32 soff) {
  u32 v;
  asm volatile("buffer_load_dword %0, %1, %2, %3 offen nt"  // codespell:ignore offen
               : "=v"(v)
               : "v"(voff), "s"(r), "s"(soff)
               : "memory");
  return v;
}

SGL_DEVICE u32x4 ld_b128_nt_cc(__amdgpu_buffer_rsrc_t r, u32 voff) {
  return __builtin_bit_cast(u32x4, __builtin_amdgcn_raw_buffer_load_b128(r, voff, 0, 2));
}

SGL_DEVICE u32 ld_b32_nt_cc(__amdgpu_buffer_rsrc_t r, u32 voff) {
  return __builtin_amdgcn_raw_buffer_load_b32(r, voff, 0, 2);
}

SGL_DEVICE int xcd_linear_idx(u32 lin, int live) {
  constexpr u32 kXcd = 8;
  if (lin >= (u32)live) return -1;
  const u32 per = (u32)live / kXcd, rem = (u32)live % kXcd;
  const u32 die = lin % kXcd, seq = lin / kXcd;
  return (int)(die * per + (die < rem ? die : rem) + seq);
}

template <bool ZERO_OUT>
__global__ __launch_bounds__(256) void quant_mxfp8_dec_kernel(
    const uint16_t* __restrict__ x,
    uint8_t* __restrict__ a_fp8,
    uint8_t* __restrict__ a_scale,
    uint16_t* __restrict__ out_bf16,
    int T,
    int H,
    int64_t ldx) {
  const int tok = blockIdx.x;
  if (tok >= T) return;
  const int tid = threadIdx.x;
  const int ng = H / 32;
  if constexpr (ZERO_OUT) {
    const int nchunks16 = (H * 2) / 16;
    u32x4* out16 = reinterpret_cast<u32x4*>(out_bf16 + (size_t)tok * H);
    const u32x4 z = {0u, 0u, 0u, 0u};
    for (int c = tid; c < nchunks16; c += 256) out16[c] = z;
  }
  for (int g = tid; g < ng; g += 256) {
    const u32x4* src = reinterpret_cast<const u32x4*>(x + (size_t)tok * ldx + g * 32);
    float v[32];
    float amax = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const u32x4 w = src[k];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float f0 = __builtin_bit_cast(float, w[i] << 16);
        const float f1 = __builtin_bit_cast(float, w[i] & 0xFFFF0000u);
        v[k * 8 + i * 2 + 0] = f0;
        v[k * 8 + i * 2 + 1] = f1;
        amax = __builtin_fmaxf(amax, __builtin_fabsf(f0));
        amax = __builtin_fmaxf(amax, __builtin_fabsf(f1));
      }
    }
    const u32 code = e8m0_ceil(__builtin_fmaxf(amax, 1e-10f) * (1.0f / kFp8Max));
    const float inv = rcp_pow2(code);
    a_scale[(size_t)tok * ng + g] = (uint8_t)code;
    u32x4 q0, q1;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      q0[i] = fp8x4(
          clamp_fp8(v[i * 4 + 0] * inv),
          clamp_fp8(v[i * 4 + 1] * inv),
          clamp_fp8(v[i * 4 + 2] * inv),
          clamp_fp8(v[i * 4 + 3] * inv));
      q1[i] = fp8x4(
          clamp_fp8(v[16 + i * 4 + 0] * inv),
          clamp_fp8(v[16 + i * 4 + 1] * inv),
          clamp_fp8(v[16 + i * 4 + 2] * inv),
          clamp_fp8(v[16 + i * 4 + 3] * inv));
    }
    u32x4* dst = reinterpret_cast<u32x4*>(a_fp8 + (size_t)tok * H + g * 32);
    dst[0] = q0;
    dst[1] = q1;
  }
}

struct FusedDecParams {
  const uint8_t* a;
  const uint8_t* a_scale;
  const uint8_t* w13;
  const uint8_t* w13_scale;
  const uint8_t* w2;
  const uint8_t* w2_scale;
  const int* sorted_ids;
  const float* sorted_wts;
  const float* topk_weights;
  const int* expert_ids;
  const int* num_valid;
  uint16_t* out_bf16;
  int T, H, I, E, topk, max_blocks;
  int rem_max;
  float beta, inv_beta, lbeta, inv_lbeta;
};

SGL_DEVICE void emit_4tiles_bf16lds(
    const f32x4 oacc[4],
    float wt,
    int lrow,
    int lgrp,
    int lane,
    uint8_t* xs_wave,
    const int* row_tok_lds,
    const int* valid_idx_lds,
    int n_valid,
    uint16_t* out_bf16,
    int H,
    int col0) {
#pragma unroll
  for (int t = 0; t < 4; ++t) {
    const u32x2 v = {bf16x2_rne(oacc[t][0] * wt, oacc[t][1] * wt), bf16x2_rne(oacc[t][2] * wt, oacc[t][3] * wt)};
    const int c = t * 2 + (lgrp >> 1);
    *reinterpret_cast<u32x2*>(xs_wave + lrow * 128 + ((c ^ (lrow & 7)) << 4) + (lgrp & 1) * 8) = v;
  }
  __builtin_amdgcn_wave_barrier();
  const int hw = lane >> 5;
  const int hcol = lane & 31;
  const int rc = hcol >> 2;
  const int rsub = (hcol & 3) * 4;
  for (int i = 0; i < n_valid; i += 2) {
    const int idx = i + hw;
    if (idx < n_valid) {
      const int r = valid_idx_lds[idx];
      const int tok = row_tok_lds[r];
      const bf16x2 val = *reinterpret_cast<const bf16x2*>(xs_wave + r * 128 + ((rc ^ (r & 7)) << 4) + rsub);
      bf16x2* dst = reinterpret_cast<bf16x2*>(out_bf16 + (size_t)tok * H + col0) + hcol;
      __builtin_amdgcn_global_atomic_fadd_v2bf16(dst, val);
    }
  }
  __builtin_amdgcn_wave_barrier();
}

__global__ __launch_bounds__(256, 2) void fused_decode_unified_nw4_kernel(const FusedDecParams p) {
  constexpr int BM = 16, NW = 4, KS1 = 28, KS2 = 3;
  constexpr int SLAB_BYTES = BM * kKStep;
  constexpr int CHUNKS = BM * 8;
  constexpr int B1_OPS = 6;
  constexpr int SLAB_OPS = 7;
  constexpr u32 kGuStride = (u32)KS1 * (u32)kTileBytes;
  constexpr u32 kTileStride = 2u * kGuStride;
  constexpr u32 kScStride = (u32)(KS1 / 2) * 256u;

  const int live_m = min((p.num_valid[0] + BM - 1) / BM, p.max_blocks);
  const int rem = live_m & 255;
  const bool split_tail = (p.rem_max > 0) && ((live_m <= 160) || (rem > 0 && rem <= p.rem_max));
  const int n_s1 = split_tail ? (live_m <= 160 ? 0 : (live_m - rem)) : live_m;
  const int n_tail_blocks = live_m - n_s1;
  const int bid = (int)blockIdx.x;
  const bool is_s3 = (bid >= n_s1);
  int pid_m, part;
  if (!is_s3) {
    pid_m = xcd_linear_idx((u32)bid, n_s1);
    part = 0;
  } else {
    const int lin_t = xcd_linear_idx((u32)(bid - n_s1), n_tail_blocks * 3);
    if (lin_t < 0) return;
    pid_m = n_s1 + lin_t / 3;
    part = lin_t % 3;
  }
  if (pid_m < 0) return;
  const int expert = p.expert_ids[pid_m];
  if (expert < 0 || expert >= p.E) return;

  const int tid = threadIdx.x, lane = tid & 63, wave = (int)to_sgpr((u32)tid >> 6);
  const int lrow = lane & 15, lgrp = lane >> 4;

  extern __shared__ __attribute__((aligned(16))) uint8_t lds[];
  uint8_t* a_lds = lds;
  u32* as_lds = reinterpret_cast<u32*>(lds + 4096);
  int* row_tok_lds = reinterpret_cast<int*>(lds + 6400);
  float* row_wt_lds = reinterpret_cast<float*>(lds + 6464);
  int* valid_idx_lds = reinterpret_cast<int*>(lds + 6528);
  int* n_valid_lds = reinterpret_cast<int*>(lds + 6592);
  uint8_t* xs_wave = lds + 6656 + wave * 2048;

  if (tid < BM) {
    const int sid = p.sorted_ids[pid_m * BM + tid];
    const int tok = sid & 0xFFFFFF;
    const int slot = (int)((u32)sid >> 24);
    row_tok_lds[tid] = tok;
    float wt = 0.f;
    if (tok < p.T) wt = p.sorted_wts ? p.sorted_wts[pid_m * BM + tid] : p.topk_weights[(size_t)tok * p.topk + slot];
    row_wt_lds[tid] = wt;
  }
  __syncthreads();
  if (tid == 0) {
    int nv = 0;
    for (int r = 0; r < BM; ++r) {
      if (row_tok_lds[r] < p.T) valid_idx_lds[nv++] = r;
    }
    n_valid_lds[0] = nv;
  }

  if (tid < (KS1 / 4) * BM) {
    const int q = tid / BM, row = tid - q * BM;
    const int tok = row_tok_lds[row];
    u32x4 d = {0, 0, 0, 0};
    if (tok < p.T) d = *reinterpret_cast<const u32x4*>(p.a_scale + (size_t)tok * (p.H / 32) + q * 16);
    u32x4 o;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      o[j] = ((d[0] >> (8 * j)) & 0xFF) | (((d[1] >> (8 * j)) & 0xFF) << 8) | (((d[2] >> (8 * j)) & 0xFF) << 16) |
             (((d[3] >> (8 * j)) & 0xFF) << 24);
    *reinterpret_cast<u32x4*>(as_lds + (q * BM + row) * 4) = o;
  }

  const bool st_live = tid < CHUNKS;
  const int st_row = st_live ? (tid >> 3) : 0;
  const int st_ch = tid & 7;
  const int st_tok = row_tok_lds[st_row];
  const u32 st_voff = (st_live && st_tok < p.T) ? (u32)st_tok * (u32)p.H + (u32)(st_ch * 16) : kOffDrop;
  const int st_lds_off = a_slab_off(st_row, st_ch);

  const auto a_rsrc = make_rsrc(p.a, (uint64_t)p.T * p.H);
  const uint64_t w13_bytes = (uint64_t)2 * p.I * (p.H / 2);
  const uint64_t w13s_bytes = (uint64_t)2 * p.I * (p.H / 32);
  const auto w13_rsrc = make_rsrc(p.w13 + (size_t)expert * w13_bytes, w13_bytes);
  const auto w13s_rsrc = make_rsrc(p.w13_scale + (size_t)expert * w13s_bytes, w13s_bytes);
  const uint64_t w2_bytes = (uint64_t)p.H * (p.I / 2);
  const uint64_t w2s_bytes = (uint64_t)p.H * 16;
  const auto w2_rsrc = make_rsrc(p.w2 + (size_t)expert * w2_bytes, w2_bytes);
  const auto w2s_rsrc = make_rsrc(p.w2_scale + (size_t)expert * w2s_bytes, w2s_bytes);

  const u32 b_lane = (u32)lane * 16u;
  const u32 s_lane = (u32)lane * 4u;

  u32x4 a_ring[2];
  u32x4 b_ring[2][2][2];

  auto issue_a = [&](int aslot, int slab) { a_ring[aslot] = ld_b128(a_rsrc, st_voff, to_sgpr((u32)slab * kKStep)); };
  auto stage_a = [&](int aslot) {
    if (st_live) *reinterpret_cast<u32x4*>(a_lds + aslot * SLAB_BYTES + st_lds_off) = a_ring[aslot];
  };

  if (!is_s3) {
    const int ntile0 = wave * 6;
    const u32 b_base = to_sgpr((u32)ntile0 * kTileStride);
    const u32 s_base = to_sgpr((u32)ntile0 * kScStride);
    u32 s_saved[6];
    auto issue_b = [&](int bslot, int slab, int sub, bool load_s) {
      const u32 bcur = b_base + to_sgpr((u32)slab * kTileBytes + (u32)(sub * 2) * kTileStride);
      const u32 scur = s_base + to_sgpr((u32)(slab >> 1) * 256u + (u32)(sub * 2) * kScStride);
#pragma unroll
      for (int tt = 0; tt < 2; ++tt) {
        b_ring[bslot][tt][0] = ld_b128_nt(w13_rsrc, b_lane, to_sgpr(bcur + (u32)tt * kTileStride));
        b_ring[bslot][tt][1] = ld_b128_nt(w13_rsrc, b_lane, to_sgpr(bcur + (u32)tt * kTileStride + kGuStride));
        if (load_s) s_saved[sub * 2 + tt] = ld_b32_nt(w13s_rsrc, s_lane, to_sgpr(scur + (u32)tt * kScStride));
      }
    };

    f32x4 acc[6][2];
#pragma unroll
    for (int t = 0; t < 6; ++t) acc[t][0] = acc[t][1] = (f32x4){0.f, 0.f, 0.f, 0.f};

    issue_a(0, 0);
    issue_b(0, 0, 0, true);
    guard<B1_OPS>(a_ring[0]);
    stage_a(0);
    __syncthreads();
    issue_a(1, 1);
    issue_b(1, 0, 1, true);

    u32 asc = 0;
    auto step = [&](auto s_tag, auto q_tag, int s) {
      constexpr int S = decltype(s_tag)::value, Q = decltype(q_tag)::value;
      constexpr int BS0 = S, BS1 = S ^ 1;
      constexpr bool EVEN = (S == 0), NEXT_EVEN = (S == 1);
      if constexpr (Q == 0) asc = as_lds[((s >> 2) * BM + lrow) * 4 + lgrp];
      const uint8_t* slab = a_lds + S * SLAB_BYTES;
      const u32x4 a_lo = *reinterpret_cast<const u32x4*>(slab + a_slab_off(lrow, lgrp));
      const u32x4 a_hi = *reinterpret_cast<const u32x4*>(slab + a_slab_off(lrow, lgrp + 4));
      const int next_s = (s + 1 < KS1) ? (s + 1) : (KS1 - 1);
      const int next2_s = (s + 2 < KS1) ? (s + 2) : (KS1 - 1);

      constexpr int W0 = 1 + (EVEN ? 6 : 4);
#pragma unroll
      for (int tt = 0; tt < 2; ++tt) {
        guard<W0>(b_ring[BS0][tt][0]);
        guard<W0>(b_ring[BS0][tt][1]);
        if constexpr (EVEN) guard<W0>(s_saved[tt]);
      }
#pragma unroll
      for (int tt = 0; tt < 2; ++tt) {
        acc[0 + tt][0] = mfma_a8w4<S * 2 + 0, Q>(b_ring[BS0][tt][0], a_lo, a_hi, acc[0 + tt][0], s_saved[tt], asc);
        acc[0 + tt][1] = mfma_a8w4<S * 2 + 1, Q>(b_ring[BS0][tt][1], a_lo, a_hi, acc[0 + tt][1], s_saved[tt], asc);
      }
      issue_b(BS0, s, 2, EVEN);

      constexpr int W1 = EVEN ? 6 : 4;
#pragma unroll
      for (int tt = 0; tt < 2; ++tt) {
        guard<W1>(b_ring[BS1][tt][0]);
        guard<W1>(b_ring[BS1][tt][1]);
        if constexpr (EVEN) guard<W1>(s_saved[2 + tt]);
      }
#pragma unroll
      for (int tt = 0; tt < 2; ++tt) {
        acc[2 + tt][0] = mfma_a8w4<S * 2 + 0, Q>(b_ring[BS1][tt][0], a_lo, a_hi, acc[2 + tt][0], s_saved[2 + tt], asc);
        acc[2 + tt][1] = mfma_a8w4<S * 2 + 1, Q>(b_ring[BS1][tt][1], a_lo, a_hi, acc[2 + tt][1], s_saved[2 + tt], asc);
      }
      issue_b(BS1, next_s, 0, NEXT_EVEN);

      stage_a(S ^ 1);
      constexpr int W2 = NEXT_EVEN ? 6 : 4;
#pragma unroll
      for (int tt = 0; tt < 2; ++tt) {
        guard<W2>(b_ring[BS0][tt][0]);
        guard<W2>(b_ring[BS0][tt][1]);
        if constexpr (EVEN) guard<W2>(s_saved[4 + tt]);
      }
#pragma unroll
      for (int tt = 0; tt < 2; ++tt) {
        acc[4 + tt][0] = mfma_a8w4<S * 2 + 0, Q>(b_ring[BS0][tt][0], a_lo, a_hi, acc[4 + tt][0], s_saved[4 + tt], asc);
        acc[4 + tt][1] = mfma_a8w4<S * 2 + 1, Q>(b_ring[BS0][tt][1], a_lo, a_hi, acc[4 + tt][1], s_saved[4 + tt], asc);
      }
      issue_a(S, next2_s);
      issue_b(BS0, next_s, 1, NEXT_EVEN);
      lds_barrier();
    };
    for (int s = 0; s < KS1; s += 4) {
      step(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, s);
      step(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, s + 1);
      step(std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{}, s + 2);
      step(std::integral_constant<int, 1>{}, std::integral_constant<int, 3>{}, s + 3);
    }
    guard<0>(a_ring[0]);
    guard<0>(a_ring[1]);
#pragma unroll
    for (int sl = 0; sl < 2; ++sl)
#pragma unroll
      for (int tt = 0; tt < 2; ++tt) {
        guard<0>(b_ring[sl][tt][0]);
        guard<0>(b_ring[sl][tt][1]);
      }
#pragma unroll
    for (int t = 0; t < 6; ++t) guard<0>(s_saved[t]);

    uint8_t* inter_lds = lds;
    uint8_t* inter_sc_bytes = lds + 6144;
    u32* inter_sc_u32 = reinterpret_cast<u32*>(inter_sc_bytes);
    __syncthreads();

#pragma unroll
    for (int g = 0; g < 3; ++g) {
      float h[8];
#pragma unroll
      for (int tt = 0; tt < 2; ++tt)
#pragma unroll
        for (int v = 0; v < 4; ++v)
          h[tt * 4 + v] =
              situ_v2(acc[2 * g + tt][0][v], acc[2 * g + tt][1][v], p.beta, p.inv_beta, p.lbeta, p.inv_lbeta);
      float amax = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) amax = __builtin_fmaxf(amax, __builtin_fabsf(h[i]));
      amax = __builtin_fmaxf(amax, __shfl_xor(amax, 16));
      amax = __builtin_fmaxf(amax, __shfl_xor(amax, 32));
      const u32 code = e8m0_ceil(__builtin_fmaxf(amax, 1e-10f) * (1.0f / kFp8Max));
      const float inv = rcp_pow2(code);
#pragma unroll
      for (int tt = 0; tt < 2; ++tt) {
        const u32 q = fp8x4(
            clamp_fp8(h[tt * 4 + 0] * inv),
            clamp_fp8(h[tt * 4 + 1] * inv),
            clamp_fp8(h[tt * 4 + 2] * inv),
            clamp_fp8(h[tt * 4 + 3] * inv));
        const int nt = ntile0 + 2 * g + tt;
        *reinterpret_cast<u32*>(inter_lds + (nt >> 3) * SLAB_BYTES + a_slab_off(lrow, nt & 7) + 4 * lgrp) = q;
      }
      if (lgrp == 0) {
        const int grp32 = (ntile0 + 2 * g) >> 1;
        inter_sc_bytes[(lrow * 4 + (grp32 & 3)) * 4 + (grp32 >> 2)] = (uint8_t)code;
      }
    }
    __syncthreads();

    const float wt = row_wt_lds[lrow];
    const int n_valid = n_valid_lds[0];
    const u32 asc2 = inter_sc_u32[lrow * 4 + lgrp];
    u32x4 a2_lo[KS2], a2_hi[KS2];
#pragma unroll
    for (int s2 = 0; s2 < KS2; ++s2) {
      a2_lo[s2] = *reinterpret_cast<const u32x4*>(inter_lds + s2 * SLAB_BYTES + a_slab_off(lrow, lgrp));
      a2_hi[s2] = *reinterpret_cast<const u32x4*>(inter_lds + s2 * SLAB_BYTES + a_slab_off(lrow, lgrp + 4));
    }

    const int n_ch64 = p.H / 64;
    u32x4 b2_0[2][KS2], b2_1[2][KS2];
    u32 sc2_0[2], sc2_1[2];
    auto load_tp = [&](u32x4 dst_b[2][KS2], u32 dst_s[2], int tp) {
      const int tile0 = tp * 2;
#pragma unroll
      for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int s2 = 0; s2 < KS2; ++s2)
          dst_b[t][s2] = ld_b128_nt_cc(w2_rsrc, (u32)(((tile0 + t) * KS2 + s2) * kTileBytes + lane * 16));
      dst_s[0] = ld_b32_nt_cc(w2s_rsrc, (((u32)tp * 2u + 0u) * 64u + (u32)lane) * 4u);
      dst_s[1] = ld_b32_nt_cc(w2s_rsrc, (((u32)tp * 2u + 1u) * 64u + (u32)lane) * 4u);
    };
    auto mfma_tp = [&](const u32x4 src_b[2][KS2], const u32 src_s[2], f32x4& out0, f32x4& out1) {
      out0 = out1 = (f32x4){0.f, 0.f, 0.f, 0.f};
      out0 = mfma_a8w4<0, 0>(src_b[0][0], a2_lo[0], a2_hi[0], out0, src_s[0], asc2);
      out1 = mfma_a8w4<1, 0>(src_b[1][0], a2_lo[0], a2_hi[0], out1, src_s[0], asc2);
      out0 = mfma_a8w4<2, 1>(src_b[0][1], a2_lo[1], a2_hi[1], out0, src_s[0], asc2);
      out1 = mfma_a8w4<3, 1>(src_b[1][1], a2_lo[1], a2_hi[1], out1, src_s[0], asc2);
      out0 = mfma_a8w4<0, 2>(src_b[0][2], a2_lo[2], a2_hi[2], out0, src_s[1], asc2);
      out1 = mfma_a8w4<1, 2>(src_b[1][2], a2_lo[2], a2_hi[2], out1, src_s[1], asc2);
    };

    load_tp(b2_0, sc2_0, wave * 2 + 0);
    load_tp(b2_1, sc2_1, wave * 2 + 1);
    for (int ch = wave; ch < n_ch64; ch += NW) {
      const int ch_next = ch + NW;
      const bool has_next = ch_next < n_ch64;
      f32x4 oacc[4];
      mfma_tp(b2_0, sc2_0, oacc[0], oacc[1]);
      if (has_next) load_tp(b2_0, sc2_0, ch_next * 2 + 0);
      mfma_tp(b2_1, sc2_1, oacc[2], oacc[3]);
      if (has_next) load_tp(b2_1, sc2_1, ch_next * 2 + 1);
      emit_4tiles_bf16lds(
          oacc, wt, lrow, lgrp, lane, xs_wave, row_tok_lds, valid_idx_lds, n_valid, p.out_bf16, p.H, ch * 64);
    }
  } else {
    const int ntile0 = part * 8 + wave * 2;
    const u32 b_base = to_sgpr((u32)ntile0 * kTileStride);
    const u32 s_base = to_sgpr((u32)ntile0 * kScStride);
    u32 s_pair[2][2];
    auto issue_b = [&](int bslot, int slab, int pslot, bool load_s) {
      const u32 bcur = b_base + to_sgpr((u32)slab * kTileBytes);
      const u32 scur = s_base + to_sgpr((u32)(slab >> 1) * 256u);
#pragma unroll
      for (int tt = 0; tt < 2; ++tt) {
        b_ring[bslot][tt][0] = ld_b128_nt(w13_rsrc, b_lane, to_sgpr(bcur + (u32)tt * kTileStride));
        b_ring[bslot][tt][1] = ld_b128_nt(w13_rsrc, b_lane, to_sgpr(bcur + (u32)tt * kTileStride + kGuStride));
        if (load_s) s_pair[pslot][tt] = ld_b32_nt(w13s_rsrc, s_lane, to_sgpr(scur + (u32)tt * kScStride));
      }
    };

    f32x4 acc[2][2];
    acc[0][0] = acc[0][1] = acc[1][0] = acc[1][1] = (f32x4){0.f, 0.f, 0.f, 0.f};

    issue_a(0, 0);
    issue_b(0, 0, 0, true);
    issue_a(1, 1);
    issue_b(1, 1, 0, false);
    guard<6 + 5>(a_ring[0]);
    stage_a(0);
    __syncthreads();

    u32 asc = 0;
    auto step = [&](auto s_tag, auto q_tag, auto p_tag, int s) {
      constexpr int S = decltype(s_tag)::value, Q = decltype(q_tag)::value, P = decltype(p_tag)::value;
      constexpr bool EVEN = (S == 0);
      constexpr int W = EVEN ? 5 : 7;
#pragma unroll
      for (int tt = 0; tt < 2; ++tt) {
        guard<W>(b_ring[S][tt][0]);
        guard<W>(b_ring[S][tt][1]);
        if constexpr (EVEN) guard<W>(s_pair[P][tt]);
      }
      if constexpr (Q == 0) asc = as_lds[((s >> 2) * BM + lrow) * 4 + lgrp];
      const uint8_t* slab = a_lds + S * SLAB_BYTES;
      const u32x4 a_lo = *reinterpret_cast<const u32x4*>(slab + a_slab_off(lrow, lgrp));
      const u32x4 a_hi = *reinterpret_cast<const u32x4*>(slab + a_slab_off(lrow, lgrp + 4));
#pragma unroll
      for (int tt = 0; tt < 2; ++tt) {
        acc[tt][0] = mfma_a8w4<S * 2 + 0, Q>(b_ring[S][tt][0], a_lo, a_hi, acc[tt][0], s_pair[P][tt], asc);
        acc[tt][1] = mfma_a8w4<S * 2 + 1, Q>(b_ring[S][tt][1], a_lo, a_hi, acc[tt][1], s_pair[P][tt], asc);
      }
      guard<EVEN ? 4 : 6>(a_ring[S ^ 1]);
      stage_a(S ^ 1);
      const int next = (s + 2 < KS1) ? (s + 2) : (KS1 - 1);
      issue_a(S, next);
      issue_b(S, next, P ^ 1, EVEN);
      lds_barrier();
    };
    for (int s = 0; s < KS1; s += 4) {
      step(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, s);
      step(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{}, s + 1);
      step(std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{}, s + 2);
      step(std::integral_constant<int, 1>{}, std::integral_constant<int, 3>{}, std::integral_constant<int, 1>{}, s + 3);
    }
    guard<0>(a_ring[0]);
    guard<0>(a_ring[1]);
#pragma unroll
    for (int sl = 0; sl < 2; ++sl)
#pragma unroll
      for (int tt = 0; tt < 2; ++tt) {
        guard<0>(b_ring[sl][tt][0]);
        guard<0>(b_ring[sl][tt][1]);
        guard<0>(s_pair[sl][tt]);
      }

    uint8_t* inter_lds = lds;
    uint8_t* inter_sc_bytes = lds + 2048;
    __syncthreads();

    {
      float h[8];
#pragma unroll
      for (int tt = 0; tt < 2; ++tt)
#pragma unroll
        for (int v = 0; v < 4; ++v)
          h[tt * 4 + v] = situ_v2(acc[tt][0][v], acc[tt][1][v], p.beta, p.inv_beta, p.lbeta, p.inv_lbeta);
      float amax = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) amax = __builtin_fmaxf(amax, __builtin_fabsf(h[i]));
      amax = __builtin_fmaxf(amax, __shfl_xor(amax, 16));
      amax = __builtin_fmaxf(amax, __shfl_xor(amax, 32));
      const u32 code = e8m0_ceil(__builtin_fmaxf(amax, 1e-10f) * (1.0f / kFp8Max));
      const float inv = rcp_pow2(code);
#pragma unroll
      for (int tt = 0; tt < 2; ++tt) {
        const u32 q = fp8x4(
            clamp_fp8(h[tt * 4 + 0] * inv),
            clamp_fp8(h[tt * 4 + 1] * inv),
            clamp_fp8(h[tt * 4 + 2] * inv),
            clamp_fp8(h[tt * 4 + 3] * inv));
        const int c2 = (wave * 2 + tt) & 7;
        *reinterpret_cast<u32*>(inter_lds + a_slab_off(lrow, c2) + 4 * lgrp) = q;
      }
      if (lgrp == 0) inter_sc_bytes[lrow * 4 + wave] = (uint8_t)code;
    }
    __syncthreads();

    const float wt = row_wt_lds[lrow];
    const int n_valid = n_valid_lds[0];
    const u32 asc2 = (u32)inter_sc_bytes[lrow * 4 + lgrp];
    const u32x4 a2_lo = *reinterpret_cast<const u32x4*>(inter_lds + a_slab_off(lrow, lgrp));
    const u32x4 a2_hi = *reinterpret_cast<const u32x4*>(inter_lds + a_slab_off(lrow, lgrp + 4));

    const u32 k1 = (u32)(part >> 1);
    const bool odd_part = (part & 1) != 0;
    const int n_ch64 = p.H / 64;

    u32x4 b2_cur[4], b2_nxt[4];
    u32 sc2_cur[2], sc2_nxt[2];
    auto load_ch = [&](u32x4 dst_b[4], u32 dst_s[2], int ch) {
      const int tp0 = ch * 2;
#pragma unroll
      for (int p_i = 0; p_i < 2; ++p_i) {
        const int tp = tp0 + p_i;
        const int tile0 = tp * 2;
        dst_b[p_i * 2 + 0] = ld_b128_nt_cc(w2_rsrc, (u32)(((tile0 + 0) * 3 + part) * kTileBytes + lane * 16));
        dst_b[p_i * 2 + 1] = ld_b128_nt_cc(w2_rsrc, (u32)(((tile0 + 1) * 3 + part) * kTileBytes + lane * 16));
        dst_s[p_i] = ld_b32_nt_cc(w2s_rsrc, (((u32)tp * 2u + k1) * 64u + (u32)lane) * 4u);
      }
    };
    auto mfma_emit = [&](const u32x4 src_b[4], const u32 src_s[2], int ch) {
      f32x4 oacc[4];
      const f32x4 zero = {0.f, 0.f, 0.f, 0.f};
      if (!odd_part) {
#pragma unroll
        for (int p_i = 0; p_i < 2; ++p_i) {
          oacc[p_i * 2 + 0] = mfma_a8w4<0, 0>(src_b[p_i * 2 + 0], a2_lo, a2_hi, zero, src_s[p_i], asc2);
          oacc[p_i * 2 + 1] = mfma_a8w4<1, 0>(src_b[p_i * 2 + 1], a2_lo, a2_hi, zero, src_s[p_i], asc2);
        }
      } else {
#pragma unroll
        for (int p_i = 0; p_i < 2; ++p_i) {
          oacc[p_i * 2 + 0] = mfma_a8w4<2, 0>(src_b[p_i * 2 + 0], a2_lo, a2_hi, zero, src_s[p_i], asc2);
          oacc[p_i * 2 + 1] = mfma_a8w4<3, 0>(src_b[p_i * 2 + 1], a2_lo, a2_hi, zero, src_s[p_i], asc2);
        }
      }
      emit_4tiles_bf16lds(
          oacc, wt, lrow, lgrp, lane, xs_wave, row_tok_lds, valid_idx_lds, n_valid, p.out_bf16, p.H, ch * 64);
    };

    load_ch(b2_cur, sc2_cur, wave);
    for (int ch = wave; ch < n_ch64; ch += NW) {
      const int ch_next = ch + NW;
      const bool has_next = ch_next < n_ch64;
      if (has_next) load_ch(b2_nxt, sc2_nxt, ch_next);
      mfma_emit(b2_cur, sc2_cur, ch);
      if (has_next) {
#pragma unroll
        for (int t = 0; t < 4; ++t) b2_cur[t] = b2_nxt[t];
        sc2_cur[0] = sc2_nxt[0];
        sc2_cur[1] = sc2_nxt[1];
      }
    }
  }
}

}  // namespace sglang::k3_a8w4

namespace sglang {

/// Host entry points of the K3 A8W4 MoE. Byte tensors (e4m3, e8m0, packed e2m1) arrive as uint8.
struct K3A8W4MoE {
  /// \brief inter[p] = MXFP8(SiTUv2(gate, up)) for every sorted row p of a BM block.
  static void gateup(
      const tvm::ffi::TensorView a,
      const tvm::ffi::TensorView a_scale,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView w_scale,
      const tvm::ffi::TensorView sorted_ids,
      const tvm::ffi::TensorView expert_ids,
      const tvm::ffi::TensorView num_valid,
      const tvm::ffi::TensorView inter,
      const tvm::ffi::TensorView inter_scale,
      const int64_t block_m,
      const double beta,
      const double linear_beta) {
    using namespace host;
    auto T_ = SymbolicSize{"num_tokens"};
    auto K_ = SymbolicSize{"hidden"};
    auto KG_ = SymbolicSize{"hidden / 32"};
    auto KP_ = SymbolicSize{"hidden / 2"};
    auto E_ = SymbolicSize{"num_experts"};
    auto N2_ = SymbolicSize{"2 * inter"};
    auto EN_ = SymbolicSize{"num_experts * 2 * inter"};
    auto S_ = SymbolicSize{"max_sorted"};
    auto B_ = SymbolicSize{"max_blocks"};
    auto V_ = SymbolicSize{"num_valid"};
    auto I_ = SymbolicSize{"inter"};
    auto IG_ = SymbolicSize{"inter / 32"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();
    TensorMatcher({T_, K_}).with_dtype<uint8_t>().with_device(device_).verify(a);
    TensorMatcher({T_, KG_}).with_dtype<uint8_t>().with_device(device_).verify(a_scale);
    TensorMatcher({E_, N2_, KP_}).with_dtype<uint8_t>().with_device(device_).verify(w);
    TensorMatcher({EN_, KG_}).with_dtype<uint8_t>().with_device(device_).verify(w_scale);
    TensorMatcher({S_}).with_dtype<int32_t>().with_device(device_).verify(sorted_ids);
    TensorMatcher({B_}).with_dtype<int32_t>().with_device(device_).verify(expert_ids);
    TensorMatcher({V_}).with_dtype<int32_t>().with_device(device_).verify(num_valid);
    TensorMatcher({S_, I_}).with_dtype<uint8_t>().with_device(device_).verify(inter);
    TensorMatcher({S_, IG_}).with_dtype<uint8_t>().with_device(device_).verify(inter_scale);

    k3_a8w4::GateUpParams p;
    p.T = static_cast<int>(T_.unwrap());
    p.K = static_cast<int>(K_.unwrap());
    p.I = static_cast<int>(I_.unwrap());
    p.E = static_cast<int>(E_.unwrap());
    p.max_blocks = static_cast<int>(B_.unwrap());
    RuntimeCheck(KP_.unwrap() * 2 == K_.unwrap() && KG_.unwrap() * 32 == K_.unwrap(), "hidden packing");
    RuntimeCheck(N2_.unwrap() == 2 * I_.unwrap() && IG_.unwrap() * 32 == I_.unwrap(), "inter packing");
    RuntimeCheck(EN_.unwrap() == E_.unwrap() * N2_.unwrap(), "w_scale rows");
    RuntimeCheck(p.K % 512 == 0, "hidden must be a multiple of 512, got ", p.K);
    RuntimeCheck(S_.unwrap() >= B_.unwrap() * block_m, "max_sorted below max_blocks * block_m");
    p.a = static_cast<const uint8_t*>(a.data_ptr());
    p.a_scale = static_cast<const uint8_t*>(a_scale.data_ptr());
    p.w = static_cast<const uint8_t*>(w.data_ptr());
    p.w_scale = static_cast<const uint8_t*>(w_scale.data_ptr());
    p.sorted_ids = static_cast<const int*>(sorted_ids.data_ptr());
    p.expert_ids = static_cast<const int*>(expert_ids.data_ptr());
    p.num_valid = static_cast<const int*>(num_valid.data_ptr());
    p.inter = static_cast<uint8_t*>(inter.data_ptr());
    p.inter_scale = static_cast<uint8_t*>(inter_scale.data_ptr());
    p.beta = static_cast<float>(beta);
    p.inv_beta = static_cast<float>(1.0 / beta);
    p.lbeta = static_cast<float>(linear_beta);
    p.inv_lbeta = static_cast<float>(1.0 / linear_beta);
    const auto stream = LaunchKernel::resolve_device(device_.unwrap());
    // A workgroup covers 4 waves x 2 tiles x 16 inter columns.
    RuntimeCheck(p.I % 128 == 0, "inter must be a multiple of 128, got ", p.I);
    switch (block_m) {
      case 16:
        k3_a8w4::launch_gateup<16, 4, 2>(p, stream);
        break;
      case 32:
        k3_a8w4::launch_gateup<32, 4, 2>(p, stream);
        break;
      case 64:
        k3_a8w4::launch_gateup<64, 4, 2>(p, stream);
        break;
      default:
        RuntimeCheck(false, "block_m must be 16, 32 or 64, got ", block_m);
    }
    RuntimeDeviceCheck();
  }

  /// \brief y[p] = bf16(inter[p] @ W2[e]^T) for every valid sorted row p, as [hidden / 512][rows][512];
  /// pos[tok * topk + slot] = p for the reduce.
  static void down(
      const tvm::ffi::TensorView inter,
      const tvm::ffi::TensorView inter_scale,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView w_scale,
      const tvm::ffi::TensorView sorted_ids,
      const tvm::ffi::TensorView expert_ids,
      const tvm::ffi::TensorView num_valid,
      const tvm::ffi::TensorView y,
      const tvm::ffi::TensorView pos,
      const tvm::ffi::TensorView topk_weights,
      const tvm::ffi::TensorView work,
      const int64_t block_m,
      const int64_t seg_blocks) {
    using namespace host;
    auto S_ = SymbolicSize{"max_sorted"};
    auto I_ = SymbolicSize{"inter"};
    auto IG_ = SymbolicSize{"inter / 32"};
    auto IP_ = SymbolicSize{"inter / 2"};
    auto E_ = SymbolicSize{"num_experts"};
    auto N_ = SymbolicSize{"hidden"};
    auto EN_ = SymbolicSize{"num_experts * hidden"};
    auto GP_ = SymbolicSize{"pad8(inter / 32)"};
    auto B_ = SymbolicSize{"max_blocks"};
    auto V_ = SymbolicSize{"num_valid"};
    auto T_ = SymbolicSize{"num_tokens"};
    auto K_ = SymbolicSize{"topk"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();
    TensorMatcher({S_, I_}).with_dtype<uint8_t>().with_device(device_).verify(inter);
    TensorMatcher({S_, IG_}).with_dtype<uint8_t>().with_device(device_).verify(inter_scale);
    TensorMatcher({E_, N_, IP_}).with_dtype<uint8_t>().with_device(device_).verify(w);
    TensorMatcher({EN_, GP_}).with_dtype<uint8_t>().with_device(device_).verify(w_scale);
    TensorMatcher({S_}).with_dtype<int32_t>().with_device(device_).verify(sorted_ids);
    TensorMatcher({B_}).with_dtype<int32_t>().with_device(device_).verify(expert_ids);
    TensorMatcher({V_}).with_dtype<int32_t>().with_device(device_).verify(num_valid);
    TensorMatcher({T_, K_}).with_dtype<float>().with_device(device_).verify(topk_weights);
    // y rows are sorted rows; pos maps (tok, slot) to one for the reduce
    auto R_ = SymbolicSize{"num_tokens * topk"};
    TensorMatcher({S_, N_}).with_dtype<bf16_t>().with_device(device_).verify(y);
    TensorMatcher({R_}).with_dtype<int32_t>().with_device(device_).verify(pos);
    RuntimeCheck(R_.unwrap() == T_.unwrap() * K_.unwrap(), "pos must hold num_tokens * topk entries");

    k3_a8w4::DownParams p{};
    p.I = static_cast<int>(I_.unwrap());
    p.N = static_cast<int>(N_.unwrap());
    p.T = static_cast<int>(T_.unwrap());
    p.topk = static_cast<int>(K_.unwrap());
    p.y = static_cast<uint16_t*>(y.data_ptr());
    p.pos = static_cast<int*>(pos.data_ptr());
    p.y_rows = static_cast<int>(S_.unwrap());
    p.E = static_cast<int>(E_.unwrap());
    p.max_blocks = static_cast<int>(B_.unwrap());
    RuntimeCheck(E_.unwrap() <= 1024, "the work list builder takes at most 1024 experts");
    RuntimeCheck(seg_blocks >= 1, "seg_blocks must be >= 1");
    // sum over experts of ceil(blocks / seg_blocks) < max_blocks / seg_blocks + num_experts
    p.seg_blocks = static_cast<int>(seg_blocks);
    p.max_items = static_cast<int>((B_.unwrap() + seg_blocks - 1) / seg_blocks + E_.unwrap());
    auto W_ = SymbolicSize{"work ints"};
    TensorMatcher({W_}).with_dtype<int32_t>().with_device(device_).verify(work);
    RuntimeCheck(W_.unwrap() >= 4 * (1 + p.max_items), "work must hold 4 * (1 + max_items) ints");
    RuntimeCheck(reinterpret_cast<uintptr_t>(work.data_ptr()) % 16 == 0, "work must be 16 B aligned");
    p.items = static_cast<const int4*>(work.data_ptr());
    RuntimeCheck(IP_.unwrap() * 2 == I_.unwrap() && IG_.unwrap() * 32 == I_.unwrap(), "inter packing");
    RuntimeCheck(GP_.unwrap() == (IG_.unwrap() + 7) / 8 * 8, "w_scale columns must be pad8(inter / 32)");
    RuntimeCheck(EN_.unwrap() == E_.unwrap() * N_.unwrap(), "w_scale rows");
    // 8 waves x 64 columns a workgroup: hidden splits into 512-column chunks
    RuntimeCheck(p.N % 512 == 0, "hidden must be a multiple of 512, got ", p.N);
    RuntimeCheck(S_.unwrap() >= B_.unwrap() * block_m, "max_sorted below max_blocks * block_m");
    RuntimeCheck(S_.unwrap() * 512 * 2 < (int64_t{1} << 32), "y chunk must stay under 4 GB");
    p.inter = static_cast<const uint8_t*>(inter.data_ptr());
    p.inter_scale = static_cast<const uint8_t*>(inter_scale.data_ptr());
    p.w = static_cast<const uint8_t*>(w.data_ptr());
    p.w_scale = static_cast<const uint8_t*>(w_scale.data_ptr());
    p.sorted_ids = static_cast<const int*>(sorted_ids.data_ptr());
    p.expert_ids = static_cast<const int*>(expert_ids.data_ptr());
    p.num_valid = static_cast<const int*>(num_valid.data_ptr());
    const auto stream = LaunchKernel::resolve_device(device_.unwrap());
    // KS = inter / 128 k-steps, instantiated for 3 and 4
    RuntimeCheck(p.I == 384 || p.I == 512, "inter must be 384 or 512, got ", p.I);
    auto go = [&](auto ks) {
      constexpr int KS = decltype(ks)::value;
      switch (block_m) {
        case 16:
          k3_a8w4::launch_down_ws<16, 8, KS>(p, stream);
          break;
        case 32:
          k3_a8w4::launch_down_ws<32, 8, KS>(p, stream);
          break;
        case 64:
          k3_a8w4::launch_down_ws<64, 8, KS>(p, stream);
          break;
        default:
          RuntimeCheck(false, "block_m must be 16, 32 or 64, got ", block_m);
      }
    };
    if (p.I == 384)
      go(std::integral_constant<int, 3>{});
    else
      go(std::integral_constant<int, 4>{});
    RuntimeDeviceCheck();
  }

  /// \brief out[tok] = bf16(sum_slot topk_weights[tok][slot] * y[pos[tok * topk + slot]]), fp32 sum;
  /// y is [hidden / chunk_cols][rows][chunk_cols], as down writes it.
  static void sort(
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView sorted_ids,
      const tvm::ffi::TensorView expert_ids,
      const tvm::ffi::TensorView num_valid,
      const tvm::ffi::TensorView count,
      const int64_t block_m) {
    using namespace host;
    auto T_ = SymbolicSize{"num_tokens"};
    auto K_ = SymbolicSize{"topk"};
    auto S_ = SymbolicSize{"max_sorted"};
    auto B_ = SymbolicSize{"max_blocks"};
    auto V_ = SymbolicSize{"num_valid"};
    auto E_ = SymbolicSize{"num_experts"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();
    TensorMatcher({T_, K_}).with_dtype<int32_t>().with_device(device_).verify(topk_ids);
    TensorMatcher({S_}).with_dtype<int32_t>().with_device(device_).verify(sorted_ids);
    TensorMatcher({B_}).with_dtype<int32_t>().with_device(device_).verify(expert_ids);
    TensorMatcher({V_}).with_dtype<int32_t>().with_device(device_).verify(num_valid);
    TensorMatcher({E_}).with_dtype<int32_t>().with_device(device_).verify(count);
    const int64_t E = E_.unwrap();
    RuntimeCheck(E >= 1 && E <= k3_a8w4::kSortMaxE, "1..1024 experts");
    RuntimeCheck(V_.unwrap() >= 2, "num_valid holds 2 ints");
    const int64_t n = T_.unwrap() * K_.unwrap();
    // every expert's rows padded to whole blocks: at most n + E * (block_m - 1) rows
    RuntimeCheck(S_.unwrap() >= n + E * (block_m - 1) && B_.unwrap() * block_m >= S_.unwrap(),
                 "sorted_ids / expert_ids too short");
    RuntimeCheck(T_.unwrap() < (1 << 24) && K_.unwrap() <= 128 && n < (1LL << 31), "token / slot packing");
    const auto stream = LaunchKernel::resolve_device(device_.unwrap());
    // count must arrive zeroed
    const int grid = static_cast<int>((n + k3_a8w4::kSortThreads * k3_a8w4::kSortPerThread - 1) /
                                      (k3_a8w4::kSortThreads * k3_a8w4::kSortPerThread));
    const int* ids = static_cast<const int*>(topk_ids.data_ptr());
    int* cnt = static_cast<int*>(count.data_ptr());
    if (grid > 0)
      hipLaunchKernelGGL(
          k3_a8w4::sort_count_kernel, dim3(grid), dim3(k3_a8w4::kSortThreads), 0, stream, ids, (int)n, (int)E, cnt);
    hipLaunchKernelGGL(
        k3_a8w4::sort_offsets_kernel,
        dim3(1),
        dim3(1024),
        0,
        stream,
        cnt,
        (int)E,
        (int)T_.unwrap(),
        (int)K_.unwrap(),
        (int)block_m,
        static_cast<int*>(sorted_ids.data_ptr()),
        static_cast<int*>(expert_ids.data_ptr()),
        static_cast<int*>(num_valid.data_ptr()));
    if (grid > 0)
      hipLaunchKernelGGL(
          k3_a8w4::sort_scatter_kernel,
          dim3(grid),
          dim3(k3_a8w4::kSortThreads),
          0,
          stream,
          ids,
          (int)n,
          (int)K_.unwrap(),
          (int)E,
          cnt,
          static_cast<int*>(sorted_ids.data_ptr()));
    RuntimeDeviceCheck();
  }

  static void gateup_a4w4(
      const tvm::ffi::TensorView a,
      const tvm::ffi::TensorView a_scale,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView w_scale,
      const tvm::ffi::TensorView sorted_ids,
      const tvm::ffi::TensorView expert_ids,
      const tvm::ffi::TensorView num_valid,
      const tvm::ffi::TensorView inter,
      const tvm::ffi::TensorView inter_scale,
      const int64_t block_m,
      const double beta,
      const double linear_beta) {
    using namespace host;
    auto T_ = SymbolicSize{"num_tokens"};
    auto KP_ = SymbolicSize{"hidden / 2"};
    auto KG_ = SymbolicSize{"hidden / 32"};
    auto E_ = SymbolicSize{"num_experts"};
    auto N2_ = SymbolicSize{"2 * inter"};
    auto EN_ = SymbolicSize{"num_experts * 2 * inter"};
    auto S_ = SymbolicSize{"max_sorted"};
    auto B_ = SymbolicSize{"max_blocks"};
    auto V_ = SymbolicSize{"num_valid"};
    auto IP_ = SymbolicSize{"inter / 2"};
    auto IG_ = SymbolicSize{"inter / 32"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();
    TensorMatcher({T_, KP_}).with_dtype<uint8_t>().with_device(device_).verify(a);
    TensorMatcher({T_, KG_}).with_dtype<uint8_t>().with_device(device_).verify(a_scale);
    TensorMatcher({E_, N2_, KP_}).with_dtype<uint8_t>().with_device(device_).verify(w);
    TensorMatcher({EN_, KG_}).with_dtype<uint8_t>().with_device(device_).verify(w_scale);
    TensorMatcher({S_}).with_dtype<int32_t>().with_device(device_).verify(sorted_ids);
    TensorMatcher({B_}).with_dtype<int32_t>().with_device(device_).verify(expert_ids);
    TensorMatcher({V_}).with_dtype<int32_t>().with_device(device_).verify(num_valid);
    TensorMatcher({S_, IP_}).with_dtype<uint8_t>().with_device(device_).verify(inter);
    TensorMatcher({S_, IG_}).with_dtype<uint8_t>().with_device(device_).verify(inter_scale);

    k3_a8w4::GateUpParams p;
    p.T = static_cast<int>(T_.unwrap());
    p.K = static_cast<int>(KP_.unwrap() * 2);
    p.I = static_cast<int>(IP_.unwrap() * 2);
    p.E = static_cast<int>(E_.unwrap());
    p.max_blocks = static_cast<int>(B_.unwrap());
    RuntimeCheck(KG_.unwrap() * 32 == p.K, "hidden packing");
    RuntimeCheck(N2_.unwrap() == 2 * p.I && IG_.unwrap() * 32 == p.I, "inter packing");
    RuntimeCheck(EN_.unwrap() == E_.unwrap() * N2_.unwrap(), "w_scale rows");
    RuntimeCheck(p.K % 512 == 0, "hidden must be a multiple of 512, got ", p.K);
    RuntimeCheck(S_.unwrap() >= B_.unwrap() * block_m, "max_sorted below max_blocks * block_m");
    p.a = static_cast<const uint8_t*>(a.data_ptr());
    p.a_scale = static_cast<const uint8_t*>(a_scale.data_ptr());
    p.w = static_cast<const uint8_t*>(w.data_ptr());
    p.w_scale = static_cast<const uint8_t*>(w_scale.data_ptr());
    p.sorted_ids = static_cast<const int*>(sorted_ids.data_ptr());
    p.expert_ids = static_cast<const int*>(expert_ids.data_ptr());
    p.num_valid = static_cast<const int*>(num_valid.data_ptr());
    p.inter = static_cast<uint8_t*>(inter.data_ptr());
    p.inter_scale = static_cast<uint8_t*>(inter_scale.data_ptr());
    p.beta = static_cast<float>(beta);
    p.inv_beta = static_cast<float>(1.0 / beta);
    p.lbeta = static_cast<float>(linear_beta);
    p.inv_lbeta = static_cast<float>(1.0 / linear_beta);
    const auto stream = LaunchKernel::resolve_device(device_.unwrap());
    RuntimeCheck(p.I % 128 == 0, "inter must be a multiple of 128, got ", p.I);
    switch (block_m) {
      case 16:
        k3_a8w4::launch_gateup_a4w4<16, 4, 2>(p, stream);
        break;
      case 32:
        k3_a8w4::launch_gateup_a4w4<32, 4, 2>(p, stream);
        break;
      case 64:
        k3_a8w4::launch_gateup_a4w4<64, 4, 2>(p, stream);
        break;
      case 128:
        k3_a8w4::launch_gateup_a4w4<128, 8, 1>(p, stream);
        break;
      default:
        RuntimeCheck(false, "block_m must be 16, 32, 64 or 128, got ", block_m);
    }
    RuntimeDeviceCheck();
  }

  static void down_a4w4(
      const tvm::ffi::TensorView inter,
      const tvm::ffi::TensorView inter_scale,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView w_scale,
      const tvm::ffi::TensorView sorted_ids,
      const tvm::ffi::TensorView expert_ids,
      const tvm::ffi::TensorView num_valid,
      const tvm::ffi::TensorView y,
      const tvm::ffi::TensorView pos,
      const tvm::ffi::TensorView topk_weights,
      const tvm::ffi::TensorView work,
      const int64_t block_m,
      const int64_t seg_blocks) {
    using namespace host;
    auto S_ = SymbolicSize{"max_sorted"};
    auto IP_ = SymbolicSize{"inter / 2"};
    auto IG_ = SymbolicSize{"inter / 32"};
    auto E_ = SymbolicSize{"num_experts"};
    auto N_ = SymbolicSize{"hidden"};
    auto EN_ = SymbolicSize{"num_experts * hidden"};
    auto GP_ = SymbolicSize{"pad8(inter / 32)"};
    auto B_ = SymbolicSize{"max_blocks"};
    auto V_ = SymbolicSize{"num_valid"};
    auto T_ = SymbolicSize{"num_tokens"};
    auto K_ = SymbolicSize{"topk"};
    auto R_ = SymbolicSize{"num_tokens * topk"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();
    TensorMatcher({S_, IP_}).with_dtype<uint8_t>().with_device(device_).verify(inter);
    TensorMatcher({S_, IG_}).with_dtype<uint8_t>().with_device(device_).verify(inter_scale);
    TensorMatcher({E_, N_, IP_}).with_dtype<uint8_t>().with_device(device_).verify(w);
    TensorMatcher({EN_, GP_}).with_dtype<uint8_t>().with_device(device_).verify(w_scale);
    TensorMatcher({S_}).with_dtype<int32_t>().with_device(device_).verify(sorted_ids);
    TensorMatcher({B_}).with_dtype<int32_t>().with_device(device_).verify(expert_ids);
    TensorMatcher({V_}).with_dtype<int32_t>().with_device(device_).verify(num_valid);
    TensorMatcher({T_, K_}).with_dtype<float>().with_device(device_).verify(topk_weights);
    TensorMatcher({S_, N_}).with_dtype<bf16_t>().with_device(device_).verify(y);
    TensorMatcher({R_}).with_dtype<int32_t>().with_device(device_).verify(pos);
    RuntimeCheck(R_.unwrap() == T_.unwrap() * K_.unwrap(), "pos must hold num_tokens * topk entries");

    k3_a8w4::DownParams p{};
    p.I = static_cast<int>(IP_.unwrap() * 2);
    p.N = static_cast<int>(N_.unwrap());
    p.T = static_cast<int>(T_.unwrap());
    p.topk = static_cast<int>(K_.unwrap());
    p.y = static_cast<uint16_t*>(y.data_ptr());
    p.pos = static_cast<int*>(pos.data_ptr());
    p.y_rows = static_cast<int>(S_.unwrap());
    p.E = static_cast<int>(E_.unwrap());
    p.max_blocks = static_cast<int>(B_.unwrap());
    RuntimeCheck(E_.unwrap() <= 1024, "the work list builder takes at most 1024 experts");
    RuntimeCheck(seg_blocks >= 1, "seg_blocks must be >= 1");
    p.seg_blocks = static_cast<int>(seg_blocks);
    p.max_items = static_cast<int>((B_.unwrap() + seg_blocks - 1) / seg_blocks + E_.unwrap());
    auto W_ = SymbolicSize{"work ints"};
    TensorMatcher({W_}).with_dtype<int32_t>().with_device(device_).verify(work);
    RuntimeCheck(W_.unwrap() >= 4 * (1 + p.max_items), "work must hold 4 * (1 + max_items) ints");
    RuntimeCheck(reinterpret_cast<uintptr_t>(work.data_ptr()) % 16 == 0, "work must be 16 B aligned");
    p.items = static_cast<const int4*>(work.data_ptr());
    RuntimeCheck(IG_.unwrap() * 32 == p.I, "inter packing");
    RuntimeCheck(GP_.unwrap() == (IG_.unwrap() + 7) / 8 * 8, "w_scale columns must be pad8(inter / 32)");
    RuntimeCheck(EN_.unwrap() == E_.unwrap() * N_.unwrap(), "w_scale rows");
    RuntimeCheck(p.N % 512 == 0, "hidden must be a multiple of 512, got ", p.N);
    RuntimeCheck(S_.unwrap() >= B_.unwrap() * block_m, "max_sorted below max_blocks * block_m");
    RuntimeCheck(S_.unwrap() * 512 * 2 < (int64_t{1} << 32), "y chunk must stay under 4 GB");
    p.inter = static_cast<const uint8_t*>(inter.data_ptr());
    p.inter_scale = static_cast<const uint8_t*>(inter_scale.data_ptr());
    p.w = static_cast<const uint8_t*>(w.data_ptr());
    p.w_scale = static_cast<const uint8_t*>(w_scale.data_ptr());
    p.sorted_ids = static_cast<const int*>(sorted_ids.data_ptr());
    p.expert_ids = static_cast<const int*>(expert_ids.data_ptr());
    p.num_valid = static_cast<const int*>(num_valid.data_ptr());
    const auto stream = LaunchKernel::resolve_device(device_.unwrap());
    RuntimeCheck(p.I == 384 || p.I == 512, "inter must be 384 or 512, got ", p.I);
    auto go = [&](auto ks) {
      constexpr int KS = decltype(ks)::value;
      switch (block_m) {
        case 16:
          k3_a8w4::launch_down_ws_a4w4<16, 8, KS>(p, stream);
          break;
        case 32:
          k3_a8w4::launch_down_ws_a4w4<32, 8, KS>(p, stream);
          break;
        case 64:
          k3_a8w4::launch_down_ws_a4w4<64, 8, KS>(p, stream);
          break;
        case 128:
          k3_a8w4::launch_down_ws_a4w4<128, 8, KS>(p, stream);
          break;
        default:
          RuntimeCheck(false, "block_m must be 16, 32, 64 or 128, got ", block_m);
      }
    };
    if (p.I == 384)
      go(std::integral_constant<int, 3>{});
    else
      go(std::integral_constant<int, 4>{});
    RuntimeDeviceCheck();
  }

  static void reduce(
      const tvm::ffi::TensorView y,
      const tvm::ffi::TensorView topk_weights,
      const tvm::ffi::TensorView pos,
      const tvm::ffi::TensorView out,
      const int64_t chunk_cols) {
    using namespace host;
    auto T_ = SymbolicSize{"num_tokens"};
    auto K_ = SymbolicSize{"topk"};
    auto R_ = SymbolicSize{"y rows"};
    auto N_ = SymbolicSize{"hidden"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();
    TensorMatcher({R_, N_}).with_dtype<bf16_t>().with_device(device_).verify(y);
    TensorMatcher({T_, K_}).with_dtype<float>().with_device(device_).verify(topk_weights);
    TensorMatcher({T_, N_}).with_strides({-1, 1}).with_dtype<bf16_t>().with_device(device_).verify(out);
    auto P_ = SymbolicSize{"num_tokens * topk"};
    TensorMatcher({P_}).with_dtype<int32_t>().with_device(device_).verify(pos);
    RuntimeCheck(P_.unwrap() == T_.unwrap() * K_.unwrap(), "pos must hold num_tokens * topk entries");
    RuntimeCheck(N_.unwrap() % 8 == 0 && out.stride(0) % 8 == 0, "16-byte rows");
    RuntimeCheck(K_.unwrap() == 16, "topk must be 16, got ", K_.unwrap());
    RuntimeCheck(chunk_cols > 0 && chunk_cols % 8 == 0 && N_.unwrap() % chunk_cols == 0, "chunk_cols");
    const auto stream = LaunchKernel::resolve_device(device_.unwrap());
    if (T_.unwrap() == 0) return;
    const int64_t rsrc_bytes =
        (chunk_cols >= 512 && (chunk_cols & 511) == 0) ? R_.unwrap() * chunk_cols * 2 : R_.unwrap() * N_.unwrap() * 2;
    RuntimeCheck(rsrc_bytes < (int64_t{1} << 32), "y chunk must stay under 4 GB");
    k3_a8w4::launch_reduce<16>(
        static_cast<const uint16_t*>(y.data_ptr()),
        static_cast<uint64_t>(R_.unwrap() * N_.unwrap() * 2),
        static_cast<const float*>(topk_weights.data_ptr()),
        static_cast<const int*>(pos.data_ptr()),
        static_cast<uint16_t*>(out.data_ptr()),
        static_cast<int>(T_.unwrap()),
        static_cast<int>(N_.unwrap()),
        out.stride(0),
        static_cast<int>(chunk_cols),
        static_cast<int>(R_.unwrap()),
        stream);
    RuntimeDeviceCheck();
  }

  /// \brief Compact-y A4W4 down + reduce: writes int8 [hidden / 512][rows][512] + bf16 scales
  /// [hidden / 512][rows][8] and reduces weighted fp32 sums into bf16 out [T, hidden] (or
  /// rank-major chunked [rs_world * rs_rows_per_rank, hidden] when rs_chunk_rows > 0).
  static void down_reduce_a4w4_i8_impl(
      const tvm::ffi::TensorView inter,
      const tvm::ffi::TensorView inter_scale,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView w_scale,
      const tvm::ffi::TensorView sorted_ids,
      const tvm::ffi::TensorView expert_ids,
      const tvm::ffi::TensorView num_valid,
      const tvm::ffi::TensorView y_i8,
      const tvm::ffi::TensorView y_sc,
      const tvm::ffi::TensorView pos,
      const tvm::ffi::TensorView topk_weights,
      const tvm::ffi::TensorView work,
      const tvm::ffi::TensorView out,
      const int64_t block_m,
      const int64_t seg_blocks,
      const int64_t rs_world,
      const int64_t rs_rows_per_rank,
      const int64_t rs_chunk_rows) {
    using namespace host;
    auto S_ = SymbolicSize{"max_sorted"};
    auto IP_ = SymbolicSize{"inter / 2"};
    auto IG_ = SymbolicSize{"inter / 32"};
    auto E_ = SymbolicSize{"num_experts"};
    auto N_ = SymbolicSize{"hidden"};
    auto EN_ = SymbolicSize{"num_experts * hidden"};
    auto GP_ = SymbolicSize{"pad8(inter / 32)"};
    auto B_ = SymbolicSize{"max_blocks"};
    auto V_ = SymbolicSize{"num_valid"};
    auto T_ = SymbolicSize{"num_tokens"};
    auto K_ = SymbolicSize{"topk"};
    auto R_ = SymbolicSize{"num_tokens * topk"};
    auto SG_ = SymbolicSize{"hidden / 64"};
    auto O_ = SymbolicSize{"out_rows"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();
    TensorMatcher({S_, IP_}).with_dtype<uint8_t>().with_device(device_).verify(inter);
    TensorMatcher({S_, IG_}).with_dtype<uint8_t>().with_device(device_).verify(inter_scale);
    TensorMatcher({E_, N_, IP_}).with_dtype<uint8_t>().with_device(device_).verify(w);
    TensorMatcher({EN_, GP_}).with_dtype<uint8_t>().with_device(device_).verify(w_scale);
    TensorMatcher({S_}).with_dtype<int32_t>().with_device(device_).verify(sorted_ids);
    TensorMatcher({B_}).with_dtype<int32_t>().with_device(device_).verify(expert_ids);
    TensorMatcher({V_}).with_dtype<int32_t>().with_device(device_).verify(num_valid);
    TensorMatcher({T_, K_}).with_dtype<float>().with_device(device_).verify(topk_weights);
    TensorMatcher({S_, N_}).with_dtype<uint8_t>().with_device(device_).verify(y_i8);
    TensorMatcher({S_, SG_}).with_dtype<bf16_t>().with_device(device_).verify(y_sc);
    TensorMatcher({R_}).with_dtype<int32_t>().with_device(device_).verify(pos);
    TensorMatcher({O_, N_}).with_strides({-1, 1}).with_dtype<bf16_t>().with_device(device_).verify(out);
    if (rs_chunk_rows > 0) {
      RuntimeCheck(
          rs_world > 0 && rs_rows_per_rank > 0, "rs_world and rs_rows_per_rank must be > 0 when rs_chunk_rows > 0");
      RuntimeCheck(
          O_.unwrap() == rs_world * rs_rows_per_rank && O_.unwrap() >= T_.unwrap(),
          "chunked RS out rows must equal rs_world * rs_rows_per_rank >= num_tokens");
    } else {
      RuntimeCheck(O_.unwrap() == T_.unwrap(), "out rows must match num_tokens");
    }
    RuntimeCheck(R_.unwrap() == T_.unwrap() * K_.unwrap(), "pos must hold num_tokens * topk entries");
    RuntimeCheck(SG_.unwrap() * 64 == N_.unwrap(), "y_sc must hold hidden / 64 scales per row");
    RuntimeCheck(K_.unwrap() == 16, "topk must be 16, got ", K_.unwrap());
    RuntimeCheck(out.stride(0) % 8 == 0, "16-byte rows");

    k3_a8w4::DownParams p{};
    p.I = static_cast<int>(IP_.unwrap() * 2);
    p.N = static_cast<int>(N_.unwrap());
    p.T = static_cast<int>(T_.unwrap());
    p.topk = static_cast<int>(K_.unwrap());
    p.y_i8 = static_cast<uint8_t*>(y_i8.data_ptr());
    p.y_sc = static_cast<uint16_t*>(y_sc.data_ptr());
    p.pos = static_cast<int*>(pos.data_ptr());
    p.y_rows = static_cast<int>(S_.unwrap());
    p.E = static_cast<int>(E_.unwrap());
    p.max_blocks = static_cast<int>(B_.unwrap());
    RuntimeCheck(E_.unwrap() <= 1024, "the work list builder takes at most 1024 experts");
    RuntimeCheck(seg_blocks >= 1, "seg_blocks must be >= 1");
    p.seg_blocks = static_cast<int>(seg_blocks);
    p.max_items = static_cast<int>((B_.unwrap() + seg_blocks - 1) / seg_blocks + E_.unwrap());
    auto W_ = SymbolicSize{"work ints"};
    TensorMatcher({W_}).with_dtype<int32_t>().with_device(device_).verify(work);
    RuntimeCheck(W_.unwrap() >= 4 * (1 + p.max_items), "work must hold 4 * (1 + max_items) ints");
    RuntimeCheck(reinterpret_cast<uintptr_t>(work.data_ptr()) % 16 == 0, "work must be 16 B aligned");
    p.items = static_cast<const int4*>(work.data_ptr());
    RuntimeCheck(IG_.unwrap() * 32 == p.I, "inter packing");
    RuntimeCheck(GP_.unwrap() == (IG_.unwrap() + 7) / 8 * 8, "w_scale columns must be pad8(inter / 32)");
    RuntimeCheck(EN_.unwrap() == E_.unwrap() * N_.unwrap(), "w_scale rows");
    RuntimeCheck(p.N % 512 == 0, "hidden must be a multiple of 512, got ", p.N);
    RuntimeCheck(S_.unwrap() >= B_.unwrap() * block_m, "max_sorted below max_blocks * block_m");
    RuntimeCheck(S_.unwrap() * 512 < (int64_t{1} << 32), "y_i8 chunk must stay under 4 GB");
    p.inter = static_cast<const uint8_t*>(inter.data_ptr());
    p.inter_scale = static_cast<const uint8_t*>(inter_scale.data_ptr());
    p.w = static_cast<const uint8_t*>(w.data_ptr());
    p.w_scale = static_cast<const uint8_t*>(w_scale.data_ptr());
    p.sorted_ids = static_cast<const int*>(sorted_ids.data_ptr());
    p.expert_ids = static_cast<const int*>(expert_ids.data_ptr());
    p.num_valid = static_cast<const int*>(num_valid.data_ptr());
    const auto stream = LaunchKernel::resolve_device(device_.unwrap());
    if (p.T == 0) return;
    RuntimeCheck(p.I == 384 || p.I == 512, "inter must be 384 or 512, got ", p.I);
    auto go = [&](auto ks) {
      constexpr int KS = decltype(ks)::value;
      switch (block_m) {
        case 16:
          k3_a8w4::launch_down_ws_a4w4_i8<16, 8, KS>(p, stream);
          break;
        case 32:
          k3_a8w4::launch_down_ws_a4w4_i8<32, 8, KS>(p, stream);
          break;
        case 64:
          k3_a8w4::launch_down_ws_a4w4_i8<64, 8, KS>(p, stream);
          break;
        case 128:
          k3_a8w4::launch_down_ws_a4w4_i8<128, 8, KS>(p, stream);
          break;
        default:
          RuntimeCheck(false, "block_m must be 16, 32, 64 or 128, got ", block_m);
      }
    };
    if (p.I == 384)
      go(std::integral_constant<int, 3>{});
    else
      go(std::integral_constant<int, 4>{});
    k3_a8w4::launch_reduce_i8<16>(
        p.y_i8,
        p.y_sc,
        static_cast<const float*>(topk_weights.data_ptr()),
        p.pos,
        static_cast<uint16_t*>(out.data_ptr()),
        p.T,
        p.N,
        out.stride(0),
        p.y_rows,
        stream,
        static_cast<int>(rs_world),
        static_cast<int>(rs_rows_per_rank),
        static_cast<int>(rs_chunk_rows));
    RuntimeDeviceCheck();
  }

  static void down_reduce_a4w4_i8(
      const tvm::ffi::TensorView inter,
      const tvm::ffi::TensorView inter_scale,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView w_scale,
      const tvm::ffi::TensorView sorted_ids,
      const tvm::ffi::TensorView expert_ids,
      const tvm::ffi::TensorView num_valid,
      const tvm::ffi::TensorView y_i8,
      const tvm::ffi::TensorView y_sc,
      const tvm::ffi::TensorView pos,
      const tvm::ffi::TensorView topk_weights,
      const tvm::ffi::TensorView work,
      const tvm::ffi::TensorView out,
      const int64_t block_m,
      const int64_t seg_blocks) {
    down_reduce_a4w4_i8_impl(
        inter,
        inter_scale,
        w,
        w_scale,
        sorted_ids,
        expert_ids,
        num_valid,
        y_i8,
        y_sc,
        pos,
        topk_weights,
        work,
        out,
        block_m,
        seg_blocks,
        0,
        0,
        0);
  }

  static void down_reduce_a4w4_i8_rs(
      const tvm::ffi::TensorView inter,
      const tvm::ffi::TensorView inter_scale,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView w_scale,
      const tvm::ffi::TensorView sorted_ids,
      const tvm::ffi::TensorView expert_ids,
      const tvm::ffi::TensorView num_valid,
      const tvm::ffi::TensorView y_i8,
      const tvm::ffi::TensorView y_sc,
      const tvm::ffi::TensorView pos,
      const tvm::ffi::TensorView topk_weights,
      const tvm::ffi::TensorView work,
      const tvm::ffi::TensorView out,
      const int64_t block_m,
      const int64_t seg_blocks,
      const int64_t rs_world,
      const int64_t rs_rows_per_rank,
      const int64_t rs_chunk_rows) {
    down_reduce_a4w4_i8_impl(
        inter,
        inter_scale,
        w,
        w_scale,
        sorted_ids,
        expert_ids,
        num_valid,
        y_i8,
        y_sc,
        pos,
        topk_weights,
        work,
        out,
        block_m,
        seg_blocks,
        rs_world,
        rs_rows_per_rank,
        rs_chunk_rows);
  }

  /// \brief Fused 1-stage gfx950 A8W4 decode MoE (H=3584, I=384, BM=16, topk=16).
  static void fused_decode_a8w4(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView a_fp8,
      const tvm::ffi::TensorView a_scale,
      const tvm::ffi::TensorView w13,
      const tvm::ffi::TensorView w13_scale,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView w2_scale,
      const tvm::ffi::TensorView sorted_ids,
      const tvm::ffi::TensorView sorted_wts,
      const tvm::ffi::TensorView topk_weights,
      const tvm::ffi::TensorView expert_ids,
      const tvm::ffi::TensorView num_valid,
      const tvm::ffi::TensorView out,
      const double beta,
      const double linear_beta,
      const int64_t rem_max,
      const bool out_already_zeroed) {
    using namespace host;
    auto T_ = SymbolicSize{"num_tokens"};
    auto H_ = SymbolicSize{"hidden"};
    auto HG_ = SymbolicSize{"hidden / 32"};
    auto HP_ = SymbolicSize{"hidden / 2"};
    auto E_ = SymbolicSize{"num_experts"};
    auto N2_ = SymbolicSize{"2 * inter"};
    auto EN2_ = SymbolicSize{"num_experts * 2 * inter"};
    auto IP_ = SymbolicSize{"inter / 2"};
    auto EH_ = SymbolicSize{"num_experts * hidden"};
    auto GP_ = SymbolicSize{"pad8(inter / 32)"};
    auto S_ = SymbolicSize{"max_sorted"};
    auto SW_ = SymbolicSize{"sorted_wts"};
    auto K_ = SymbolicSize{"topk"};
    auto B_ = SymbolicSize{"max_blocks"};
    auto V_ = SymbolicSize{"num_valid"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();
    TensorMatcher({T_, H_}).with_strides({-1, 1}).with_dtype<bf16_t>().with_device(device_).verify(x);
    TensorMatcher({T_, H_}).with_dtype<uint8_t>().with_device(device_).verify(a_fp8);
    TensorMatcher({T_, HG_}).with_dtype<uint8_t>().with_device(device_).verify(a_scale);
    TensorMatcher({E_, N2_, HP_}).with_dtype<uint8_t>().with_device(device_).verify(w13);
    TensorMatcher({EN2_, HG_}).with_dtype<uint8_t>().with_device(device_).verify(w13_scale);
    TensorMatcher({E_, H_, IP_}).with_dtype<uint8_t>().with_device(device_).verify(w2);
    TensorMatcher({EH_, GP_}).with_dtype<uint8_t>().with_device(device_).verify(w2_scale);
    TensorMatcher({S_}).with_dtype<int32_t>().with_device(device_).verify(sorted_ids);
    TensorMatcher({SW_}).with_dtype<float>().with_device(device_).verify(sorted_wts);
    TensorMatcher({T_, K_}).with_dtype<float>().with_device(device_).verify(topk_weights);
    TensorMatcher({B_}).with_dtype<int32_t>().with_device(device_).verify(expert_ids);
    TensorMatcher({V_}).with_dtype<int32_t>().with_device(device_).verify(num_valid);
    TensorMatcher({T_, H_}).with_dtype<bf16_t>().with_device(device_).verify(out);

    const int T = static_cast<int>(T_.unwrap());
    const int H = static_cast<int>(H_.unwrap());
    const int I = static_cast<int>(IP_.unwrap() * 2);
    const int E = static_cast<int>(E_.unwrap());
    RuntimeCheck(H == 3584 && I == 384, "fused_decode_a8w4 requires H=3584, I=384");
    RuntimeCheck(x.stride(0) % 8 == 0, "x row stride must be 16-byte aligned");
    RuntimeCheck(N2_.unwrap() == 2 * I && HG_.unwrap() * 32 == H && HP_.unwrap() * 2 == H, "H/I packing");
    RuntimeCheck(GP_.unwrap() == 16 && EN2_.unwrap() == E_.unwrap() * N2_.unwrap() && EH_.unwrap() == E_.unwrap() * H, "scale shapes");
    RuntimeCheck(K_.unwrap() == 16 && E <= 1024, "topk=16, E<=1024");
    RuntimeCheck(S_.unwrap() >= B_.unwrap() * 16, "sorted_ids size");
    RuntimeCheck(SW_.unwrap() == 0 || SW_.unwrap() >= B_.unwrap() * 16, "sorted_wts size");
    if (T == 0) return;

    const int64_t ldx = x.stride(0);
    const auto stream = LaunchKernel::resolve_device(device_.unwrap());
    if (out_already_zeroed) {
      hipLaunchKernelGGL(
          (k3_a8w4::quant_mxfp8_dec_kernel<false>),
          dim3(T),
          dim3(256),
          0,
          stream,
          static_cast<const uint16_t*>(x.data_ptr()),
          static_cast<uint8_t*>(a_fp8.data_ptr()),
          static_cast<uint8_t*>(a_scale.data_ptr()),
          static_cast<uint16_t*>(out.data_ptr()),
          T,
          H,
          ldx);
    } else {
      hipLaunchKernelGGL(
          (k3_a8w4::quant_mxfp8_dec_kernel<true>),
          dim3(T),
          dim3(256),
          0,
          stream,
          static_cast<const uint16_t*>(x.data_ptr()),
          static_cast<uint8_t*>(a_fp8.data_ptr()),
          static_cast<uint8_t*>(a_scale.data_ptr()),
          static_cast<uint16_t*>(out.data_ptr()),
          T,
          H,
          ldx);
    }

    k3_a8w4::FusedDecParams p{};
    p.a = static_cast<const uint8_t*>(a_fp8.data_ptr());
    p.a_scale = static_cast<const uint8_t*>(a_scale.data_ptr());
    p.w13 = static_cast<const uint8_t*>(w13.data_ptr());
    p.w13_scale = static_cast<const uint8_t*>(w13_scale.data_ptr());
    p.w2 = static_cast<const uint8_t*>(w2.data_ptr());
    p.w2_scale = static_cast<const uint8_t*>(w2_scale.data_ptr());
    p.sorted_ids = static_cast<const int*>(sorted_ids.data_ptr());
    p.sorted_wts = SW_.unwrap() > 0 ? static_cast<const float*>(sorted_wts.data_ptr()) : nullptr;
    p.topk_weights = static_cast<const float*>(topk_weights.data_ptr());
    p.expert_ids = static_cast<const int*>(expert_ids.data_ptr());
    p.num_valid = static_cast<const int*>(num_valid.data_ptr());
    p.out_bf16 = static_cast<uint16_t*>(out.data_ptr());
    p.T = T;
    p.H = H;
    p.I = I;
    p.E = E;
    p.topk = static_cast<int>(K_.unwrap());
    p.max_blocks = static_cast<int>(B_.unwrap());
    p.rem_max = static_cast<int>(rem_max);
    p.beta = static_cast<float>(beta);
    p.inv_beta = static_cast<float>(1.0 / beta);
    p.lbeta = static_cast<float>(linear_beta);
    p.inv_lbeta = static_cast<float>(1.0 / linear_beta);

    const int extra = p.rem_max > 0 ? (p.rem_max * 2 > 320 ? p.rem_max * 2 : 320) : 0;
    const int grid = p.max_blocks + extra;
    hipLaunchKernelGGL(k3_a8w4::fused_decode_unified_nw4_kernel, dim3(grid), dim3(256), 6656 + 4 * 2048, stream, p);
    RuntimeDeviceCheck();
  }
};

}  // namespace sglang
