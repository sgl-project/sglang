"""Token-strip GDN prefill causal conv (width 4) + fused q / k l2norm, v3 (SGLANG_GDN_PREFILL_CONV_V3):
bit-identical to v2 (and so to the Triton split launch + l2norm_fwd_kernel) at fewer issued instructions.

Same mapping and the same per-output arithmetic as v2 (a thread owns 8 channels of a sequence's token
strip; bf16 tap products, the fp32 tap sum as fma.rn.f32x2.bf16x2, SiLU acc / (1 + ex2.approx(acc * -log2 e)),
one round to bf16; kL2: fp32 squares, the pair tree ((s0+s2)+(s4+s6)) + ((s1+s3)+(s5+s7)), lanes 8/4/2/1,
sqrt.approx.ftz(eps + ss), x / den, one round). What changes is how the same values are computed:
- div.full(a, d) as ptxas expands it (scale a and d by 1/4 when |d| > 2^126, by 2^24 when |d| < 2^-126, then
  a * rcp(d)) without the dead scaling: SiLU's d = 1 + e is >= 1 or NaN, so only the 1/4 case can occur and
  it becomes one select of the scale; l2's den = sqrt(eps + ss) >= sqrt(eps) (host: eps >= 1e-30) and is
  either <= 2^64 or +inf, where x * 1/4 * rcp(inf * 1/4) = x * rcp(inf), so l2 is x * rcp(den).
- the squares and the first two tree levels packed f32x2 (the same lane-wise add.rn / mul.rn values).
- the rows in a ring of kRing registers indexed statically (no window moves), prefetching kRing - 4 rows.
- q / k and v CTAs take separate straight-line paths; full strips run without per-row guards.
"""

from __future__ import annotations

import hashlib
import os
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

CUDA_SOURCE = r'''#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>

namespace sglang {

namespace gdn_strip3 {

struct Row {
  uint32_t v[4];  // 8 bf16, channel pairs
};

SGL_DEVICE Row ld_row(const uint16_t* p) {
  const uint4 u = __ldg(reinterpret_cast<const uint4*>(p));
  return Row{{u.x, u.y, u.z, u.w}};
}

SGL_DEVICE void st_row(uint16_t* p, const Row& r) {
  *reinterpret_cast<uint4*>(p) = make_uint4(r.v[0], r.v[1], r.v[2], r.v[3]);
}

SGL_DEVICE void cp_async16(uint32_t smem, const uint16_t* g, bool pred) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %2, 0;\n\t@p cp.async.cg.shared.global [%0], [%1], 16;\n\t}"
               ::"r"(smem), "l"(g), "r"(static_cast<int>(pred)) : "memory");
}

SGL_DEVICE void cp_async_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
SGL_DEVICE void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

SGL_DEVICE Row lds_row(uint32_t smem) {
  Row r;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(r.v[0]), "=r"(r.v[1]), "=r"(r.v[2]), "=r"(r.v[3])
               : "r"(smem) : "memory");
  return r;
}

SGL_DEVICE uint32_t mul_bf16x2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

SGL_DEVICE fp32x2_t widen(uint32_t v) {
  return fp32x2_t{__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u)};
}

SGL_DEVICE fp32x2_t add2(fp32x2_t a, fp32x2_t b) {
  fp32x2_t d;
  asm("{\n\t.reg .b64 ra, rb, rd;\n\t"
      "mov.b64 ra, {%2, %3};\n\tmov.b64 rb, {%4, %5};\n\t"
      "add.rn.f32x2 rd, ra, rb;\n\tmov.b64 {%0, %1}, rd;\n\t}"
      : "=f"(d.x), "=f"(d.y)
      : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
  return d;
}

SGL_DEVICE fp32x2_t mul2(fp32x2_t a, fp32x2_t b) {
  fp32x2_t d;
  asm("{\n\t.reg .b64 ra, rb, rd;\n\t"
      "mov.b64 ra, {%2, %3};\n\tmov.b64 rb, {%4, %5};\n\t"
      "mul.rn.f32x2 rd, ra, rb;\n\tmov.b64 {%0, %1}, rd;\n\t}"
      : "=f"(d.x), "=f"(d.y)
      : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
  return d;
}

// acc + widen(p): fma.rn.f32x2.bf16x2 (widen(p) * 1.0 + acc, one rounding), as v2.
SGL_DEVICE fp32x2_t acc_bf16x2(fp32x2_t acc, uint32_t p) {
  fp32x2_t d;
  asm("{\n\t.reg .b64 rc, rd, one;\n\t"
      "mov.b64 rc, {%2, %3};\n\tmov.b64 one, {0f3F800000, 0f3F800000};\n\t"
      "fma.rn.f32x2.bf16x2.f32x2.f32x2 rd, %4, one, rc;\n\tmov.b64 {%0, %1}, rd;\n\t}"
      : "=f"(d.x), "=f"(d.y)
      : "f"(acc.x), "f"(acc.y), "r"(p));
  return d;
}

SGL_DEVICE float ex2(float z) {
  float e;
  asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(z));
  return e;
}

SGL_DEVICE float ex2_ftz(float z) {
  float e;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(z));
  return e;
}

SGL_DEVICE float rcp(float b) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(b));
  return r;
}

SGL_DEVICE float add_rn(float a, float b) {
  float d;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
}

SGL_DEVICE uint32_t round2(float x, float y) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(x, y);
  return *reinterpret_cast<const uint32_t*>(&v);
}

// v2's silu2<kFtz, false>: div.full(acc, d) for d = 1 + ex2(.) in [1, inf] or NaN, as (acc * s) * rcp(d * s)
// with s = 1/4 for d > 2^126, else 1 (div.full's own scaling; its 2^24 case needs |d| < 2^-126).
template <bool kFtz>
SGL_DEVICE fp32x2_t silu2(fp32x2_t acc) {
  const fp32x2_t t = mul2(acc, fp32x2_t{__uint_as_float(0xBFB8AA3Bu), __uint_as_float(0xBFB8AA3Bu)});
  const fp32x2_t e = kFtz ? fp32x2_t{ex2_ftz(t.x), ex2_ftz(t.y)} : fp32x2_t{ex2(t.x), ex2(t.y)};
  const fp32x2_t d = add2(e, fp32x2_t{1.0f, 1.0f});
  const fp32x2_t s{d.x > 0x1p126f ? 0.25f : 1.0f, d.y > 0x1p126f ? 0.25f : 1.0f};
  const fp32x2_t ds = mul2(d, s);
  const fp32x2_t as = mul2(acc, s);
  return mul2(fp32x2_t{rcp(ds.x), rcp(ds.y)}, as);
}

}  // namespace gdn_strip3

struct GdnConvStripV3Params {
  const uint16_t* x;                // element (c, t) at x[c + t * x_stride_tok]
  const uint16_t* weight;           // element (c, k) at weight[c * w_stride_dim + k * w_stride_k]
  const uint16_t* bias;             // [dim] (kHasBias)
  uint16_t* conv_states;            // element (line, c, k) at [line * s_seq + c * s_dim + k * s_tok]
  const int32_t* cache_indices;     // [nseq]; nullptr: sequence i uses line i
  const bool* has_initial_state;    // [nseq]; nullptr: no initial state
  const int32_t* query_start_loc;   // [nseq + 1]
  uint16_t* out;                    // flat q [T, d0] | k [T, d1 - d0] | v [T, dim - d1]
  int64_t x_stride_tok, w_stride_dim, w_stride_k, s_seq, s_dim, s_tok, total_tokens;
  int32_t dim, d0, d1, num_cache_lines, pad_slot_id;
  float l2_eps;
};

// One output row from rows t-3 .. t (a, b, c, cur).
template <bool kSilu, bool kL2, bool kEx2Ftz>
SGL_DEVICE gdn_strip3::Row conv_row(const gdn_strip3::Row& a, const gdn_strip3::Row& b, const gdn_strip3::Row& c,
                                    const gdn_strip3::Row& cur, const uint32_t (&w2)[4][4], const fp32x2_t (&acc0)[4],
                                    float l2_eps) {
  using namespace gdn_strip3;
  Row res;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    fp32x2_t acc = acc0[q];
    acc = acc_bf16x2(acc, mul_bf16x2(a.v[q], w2[0][q]));
    acc = acc_bf16x2(acc, mul_bf16x2(b.v[q], w2[1][q]));
    acc = acc_bf16x2(acc, mul_bf16x2(c.v[q], w2[2][q]));
    acc = acc_bf16x2(acc, mul_bf16x2(cur.v[q], w2[3][q]));
    if constexpr (kSilu) acc = silu2<kEx2Ftz>(acc);
    res.v[q] = round2(acc.x, acc.y);
  }
  if constexpr (kL2) {
    fp32x2_t f[4], sq[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      f[q] = widen(res.v[q]);
      sq[q] = mul2(f[q], f[q]);
    }
    // (s0+s2, s1+s3), (s4+s6, s5+s7) -> (lo, hi); lo + hi
    const fp32x2_t t = add2(add2(sq[0], sq[1]), add2(sq[2], sq[3]));
    float ss = add_rn(t.x, t.y);
    ss = add_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 8));
    ss = add_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 4));
    ss = add_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 2));
    ss = add_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 1));
    float den;
    asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(den) : "f"(add_rn(l2_eps, ss)));
    const float inv = rcp(den);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const fp32x2_t y = mul2(f[q], fp32x2_t{inv, inv});
      res.v[q] = round2(y.x, y.y);
    }
  }
  return res;
}

/**
 * Strip i = 0 .. n - 1 of one sequence: ring slot of strip row i is (i + 3) % kRing; slots 0 .. 2 hold the
 * three rows before the strip on entry. After row i, row i + kRing - 3 is loaded into row i - 3's slot.
 */
template <int kTokens, int kRing, bool kFull, bool kSilu, bool kL2, bool kEx2Ftz>
SGL_DEVICE void run_strip(gdn_strip3::Row (&ring)[kRing], const uint16_t* xp, int64_t x_step, uint16_t* op,
                          int64_t o_step, int n, const uint32_t (&w2)[4][4], const fp32x2_t (&acc0)[4], float l2_eps) {
  using namespace gdn_strip3;
#pragma unroll 1
  for (int k = 0; k < kTokens / kRing; ++k) {
    if (!kFull && k * kRing >= n) break;
#pragma unroll
    for (int u = 0; u < kRing; ++u) {
      const int i = k * kRing + u;
      if (!kFull && i >= n) break;
      const Row r = conv_row<kSilu, kL2, kEx2Ftz>(ring[u % kRing], ring[(u + 1) % kRing], ring[(u + 2) % kRing],
                                                  ring[(u + 3) % kRing], w2, acc0, l2_eps);
      st_row(op, r);
      op += o_step;
      if (i + kRing - 3 < n) ring[u] = ld_row(xp);
      xp += x_step;
    }
  }
}

/**
 * kAsync: strip rows go global -> shared with cp.async (each thread its own 16 B per row, kRing rows ahead,
 * one commit group per row), then into a 4-row register window (row i in register slot (i + 3) % 4).
 * A thread reads only what it copied itself, so cp.async.wait_group is the only synchronization.
 */
template <int kTokens, int kRing, int kUnroll, bool kFull, bool kSilu, bool kL2, bool kEx2Ftz>
SGL_DEVICE void run_strip_async(gdn_strip3::Row (&w)[4], uint32_t sbase, uint32_t sstep, const uint16_t* xp,
                                int64_t x_step, uint16_t* op, int64_t o_step, int n, const uint32_t (&w2)[4][4],
                                const fp32x2_t (&acc0)[4], float l2_eps) {
  using namespace gdn_strip3;
  // shared slot of row i: i % kRing; static when kUnroll % kRing == 0, else a group base stepping by kUnroll.
  uint32_t sg = sbase;
  const uint32_t send = sbase + kRing * sstep;
#pragma unroll 1
  for (int k = 0; k < kTokens / kUnroll; ++k) {
    if (!kFull && k * kUnroll >= n) break;
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      const int i = k * kUnroll + u;
      if (!kFull && i >= n) break;
      const uint32_t sp = (kUnroll % kRing == 0) ? sbase + (u % kRing) * sstep : sg + u * sstep;
      cp_async_wait<kRing - 1>();
      w[(u + 3) % 4] = lds_row(sp);
      const Row r = conv_row<kSilu, kL2, kEx2Ftz>(w[u % 4], w[(u + 1) % 4], w[(u + 2) % 4], w[(u + 3) % 4], w2, acc0,
                                                  l2_eps);
      st_row(op, r);
      op += o_step;
      cp_async16(sp, xp, i + kRing < n);
      cp_async_commit();
      xp += x_step;
    }
    if constexpr (kUnroll % kRing != 0) {
      sg += kUnroll * sstep;
      if (sg == send) sg = sbase;
    }
  }
  cp_async_wait<0>();
}

template <int kThreads, int kTokens, int kRing, int kMinBlocks, bool kAsync, int kUnroll, bool kSilu, bool kHasBias, bool kL2, bool kEx2Ftz>
__global__ __launch_bounds__(kThreads, kMinBlocks) void gdn_prefill_conv_strip_v3_kernel(
    const GdnConvStripV3Params __grid_constant__ p) {
  using namespace gdn_strip3;
  constexpr int kWidth = 4;
  static_assert(kRing >= 5 && (kAsync ? (kUnroll % 4 == 0 && kTokens % kUnroll == 0 && (kUnroll % kRing == 0 || kRing % kUnroll == 0)) : kTokens % kRing == 0));

  const int c0 = (static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x)) * 8;
  if (c0 >= p.dim) return;
  const int seq = blockIdx.z;
  const int64_t start = p.query_start_loc[seq];
  const int64_t len = p.query_start_loc[seq + 1] - start;
  const int64_t t_begin = static_cast<int64_t>(blockIdx.y) * kTokens;
  if (t_begin >= len) return;
  const int64_t line = p.cache_indices != nullptr ? static_cast<int64_t>(p.cache_indices[seq]) : seq;
  if (line == p.pad_slot_id) return;

  const uint16_t* x_seq = p.x + c0 + start * p.x_stride_tok;

  uint32_t w2[kWidth][4];
#pragma unroll
  for (int k = 0; k < kWidth; ++k) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint32_t lo = p.weight[(c0 + 2 * q) * p.w_stride_dim + k * p.w_stride_k];
      const uint32_t hi = p.weight[(c0 + 2 * q + 1) * p.w_stride_dim + k * p.w_stride_k];
      w2[k][q] = lo | (hi << 16);
    }
  }
  fp32x2_t acc0[4];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    if constexpr (kHasBias) {
      const float b0 = __uint_as_float(static_cast<uint32_t>(p.bias[c0 + 2 * q]) << 16);
      const float b1 = __uint_as_float(static_cast<uint32_t>(p.bias[c0 + 2 * q + 1]) << 16);
      acc0[q] = add2(fp32x2_t{0.0f, 0.0f}, fp32x2_t{b0, b1});
    } else {
      acc0[q] = fp32x2_t{0.0f, 0.0f};
    }
  }

  Row ring[kRing];
  if (t_begin == 0) {
    uint16_t* state = p.conv_states + line * p.s_seq + static_cast<int64_t>(c0) * p.s_dim;
    const bool load_init = p.has_initial_state != nullptr && p.has_initial_state[seq];
#pragma unroll
    for (int k = 0; k < kWidth - 1; ++k) {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        uint32_t v = 0;
        if (load_init) {
          v = static_cast<uint32_t>(state[(2 * q) * p.s_dim + k * p.s_tok]) |
              (static_cast<uint32_t>(state[(2 * q + 1) * p.s_dim + k * p.s_tok]) << 16);
        }
        ring[k].v[q] = v;
      }
    }
    uint16_t next_state[8][kWidth - 1];
#pragma unroll
    for (int k = 0; k < kWidth - 1; ++k) {
      const int64_t src = len - (kWidth - 1) + k;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        uint16_t v = 0;
        if (src >= 0) {
          v = x_seq[src * p.x_stride_tok + i];
        } else if (load_init && line < p.num_cache_lines) {
          v = state[i * p.s_dim + (k + len) * p.s_tok];
        }
        next_state[i][k] = v;
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
      for (int k = 0; k < kWidth - 1; ++k) {
        state[i * p.s_dim + k * p.s_tok] = next_state[i][k];
      }
    }
  } else {
#pragma unroll
    for (int k = 0; k < kWidth - 1; ++k) {
      ring[k] = ld_row(x_seq + (t_begin - (kWidth - 1) + k) * p.x_stride_tok);
    }
  }

  const int n = static_cast<int>((t_begin + kTokens < len) ? kTokens : len - t_begin);
  const uint16_t* xp = x_seq + t_begin * p.x_stride_tok;
  int64_t col_base, width;
  if (c0 < p.d0) {
    col_base = 0, width = p.d0;
  } else if (c0 < p.d1) {
    col_base = p.d0, width = p.d1 - p.d0;
  } else {
    col_base = p.d1, width = p.dim - p.d1;
  }
  uint16_t* op = p.out + col_base * p.total_tokens + (c0 - col_base) + (start + t_begin) * width;
  // q / k channels: uniform per warp (host check d1 % 256 == 0, d0 % 128 == 0).
  const bool l2 = kL2 && c0 < p.d1;
  if constexpr (kAsync) {
    __shared__ uint4 sm[kRing][kThreads];
    const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(&sm[0][threadIdx.x]));
    constexpr uint32_t sstep = kThreads * 16;
#pragma unroll
    for (int j = 0; j < kRing; ++j) {
      cp_async16(sbase + j * sstep, xp + j * p.x_stride_tok, j < n);
      cp_async_commit();
    }
    xp += kRing * p.x_stride_tok;
    Row w[4] = {ring[0], ring[1], ring[2], ring[2]};
    if (l2) {
      if (n == kTokens) {
        run_strip_async<kTokens, kRing, kUnroll, true, kSilu, kL2, kEx2Ftz>(w, sbase, sstep, xp, p.x_stride_tok, op, width, n, w2, acc0, p.l2_eps);
      } else {
        run_strip_async<kTokens, kRing, kUnroll, false, kSilu, kL2, kEx2Ftz>(w, sbase, sstep, xp, p.x_stride_tok, op, width, n, w2, acc0, p.l2_eps);
      }
    } else {
      if (n == kTokens) {
        run_strip_async<kTokens, kRing, kUnroll, true, kSilu, false, kEx2Ftz>(w, sbase, sstep, xp, p.x_stride_tok, op, width, n, w2, acc0, 0.f);
      } else {
        run_strip_async<kTokens, kRing, kUnroll, false, kSilu, false, kEx2Ftz>(w, sbase, sstep, xp, p.x_stride_tok, op, width, n, w2, acc0, 0.f);
      }
    }
    return;
  } else {
#pragma unroll
    for (int j = 3; j < kRing; ++j) {
      if (j - 3 < n) ring[j] = ld_row(xp + (j - 3) * p.x_stride_tok);
    }
    xp += (kRing - 3) * p.x_stride_tok;
    if (l2) {
      if (n == kTokens) {
        run_strip<kTokens, kRing, true, kSilu, kL2, kEx2Ftz>(ring, xp, p.x_stride_tok, op, width, n, w2, acc0, p.l2_eps);
      } else {
        run_strip<kTokens, kRing, false, kSilu, kL2, kEx2Ftz>(ring, xp, p.x_stride_tok, op, width, n, w2, acc0, p.l2_eps);
      }
    } else {
      if (n == kTokens) {
        run_strip<kTokens, kRing, true, kSilu, false, kEx2Ftz>(ring, xp, p.x_stride_tok, op, width, n, w2, acc0, 0.f);
      } else {
        run_strip<kTokens, kRing, false, kSilu, false, kEx2Ftz>(ring, xp, p.x_stride_tok, op, width, n, w2, acc0, 0.f);
      }
    }
  }
}

template <int kThreads, int kTokens, int kRing, int kMinBlocks, bool kAsync, int kUnroll, bool kSilu, bool kHasBias, bool kL2, bool kEx2Ftz>
struct GdnPrefillConvStripV3 {
  static constexpr auto kernel =
      gdn_prefill_conv_strip_v3_kernel<kThreads, kTokens, kRing, kMinBlocks, kAsync, kUnroll, kSilu, kHasBias, kL2, kEx2Ftz>;

  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView weight,
      const tvm::ffi::TensorView bias,
      const tvm::ffi::TensorView conv_states,
      const tvm::ffi::TensorView cache_indices,
      const tvm::ffi::TensorView has_initial_state,
      const tvm::ffi::TensorView query_start_loc,
      const tvm::ffi::TensorView out,
      int64_t max_seq_len,
      int64_t d0,
      int64_t d1,
      int64_t use_cache_indices,
      int64_t use_initial_state,
      int64_t pad_slot_id,
      double l2_eps) {
    using namespace host;
    RuntimeCheck(x.ndim() == 2 && x.stride(0) == 1 && x.stride(1) % 8 == 0, "x must be a [dim, T] channel-last view");
    const int64_t dim = x.size(0);
    const int64_t total = x.size(1);
    const int64_t nseq = query_start_loc.size(0) - 1;
    RuntimeCheck(dim % 8 == 0 && d0 % 8 == 0 && d1 % 8 == 0 && 0 < d0 && d0 < d1 && d1 < dim, "bad split dims");
    RuntimeCheck(out.numel() == dim * total, "out must hold dim * T elements");
    RuntimeCheck(!kL2 || (d0 % 128 == 0 && d1 % 256 == 0), "kL2 needs 128-channel heads and d1 % 256 == 0");
    RuntimeCheck(!kL2 || l2_eps >= 1e-30, "kL2 needs l2_eps >= 1e-30 (den = sqrt(eps + ss) stays normal)");
    RuntimeCheck(conv_states.ndim() == 3 && conv_states.size(1) == dim && conv_states.size(2) >= 3, "bad conv_states");
    RuntimeCheck(weight.ndim() == 2 && weight.size(0) == dim && weight.size(1) == 4, "weight must be [dim, 4]");
    RuntimeCheck(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0,
                 "x and out must be 16-byte aligned");
    if (nseq <= 0 || total == 0 || max_seq_len <= 0) return;
    const auto params = GdnConvStripV3Params{
        .x = static_cast<const uint16_t*>(x.data_ptr()),
        .weight = static_cast<const uint16_t*>(weight.data_ptr()),
        .bias = kHasBias ? static_cast<const uint16_t*>(bias.data_ptr()) : nullptr,
        .conv_states = static_cast<uint16_t*>(conv_states.data_ptr()),
        .cache_indices = use_cache_indices ? static_cast<const int32_t*>(cache_indices.data_ptr()) : nullptr,
        .has_initial_state = use_initial_state ? static_cast<const bool*>(has_initial_state.data_ptr()) : nullptr,
        .query_start_loc = static_cast<const int32_t*>(query_start_loc.data_ptr()),
        .out = static_cast<uint16_t*>(out.data_ptr()),
        .x_stride_tok = x.stride(1),
        .w_stride_dim = weight.stride(0),
        .w_stride_k = weight.stride(1),
        .s_seq = conv_states.stride(0),
        .s_dim = conv_states.stride(1),
        .s_tok = conv_states.stride(2),
        .total_tokens = total,
        .dim = static_cast<int32_t>(dim),
        .d0 = static_cast<int32_t>(d0),
        .d1 = static_cast<int32_t>(d1),
        .num_cache_lines = static_cast<int32_t>(conv_states.size(0)),
        .pad_slot_id = static_cast<int32_t>(pad_slot_id),
        .l2_eps = static_cast<float>(l2_eps),
    };
    const dim3 grid(
        static_cast<uint32_t>((dim / 8 + kThreads - 1) / kThreads),
        static_cast<uint32_t>((max_seq_len + kTokens - 1) / kTokens),
        static_cast<uint32_t>(nseq));
    LaunchKernel(grid, kThreads, x.device())(kernel, params);
  }
};

}  // namespace sglang
'''


def _source_path() -> str:
    from sglang.kernels.jit.utils.compile.cache import cache_root

    data = CUDA_SOURCE.encode()
    digest = hashlib.sha256(data).hexdigest()[:16]
    directory = cache_root() / "inline-src"
    path = directory / f"gdn_prefill_conv_strip_v3-{digest}.cuh"
    if not path.is_file() or path.read_bytes() != data:
        directory.mkdir(parents=True, exist_ok=True)
        staged = directory / f".{path.name}.{os.getpid()}.tmp"
        staged.write_bytes(data)
        os.replace(staged, path)
    return str(path)


# Default tile: (threads, tokens, ring, min blocks per SM).
DEFAULT_CFG = (128, 64, 8, 4, 1, 4)


def _b(x: bool) -> str:
    return "true" if x else "false"


@cache_once
def _jit_module(threads: int, tokens: int, ring: int, min_blocks: int, use_async: int, unroll: int, l2: bool,
                ftz: bool) -> Module:
    # fma.rn.f32x2.bf16x2 is an sm_107 family instruction: pin sm_107a as v2 does.
    from sglang.kernels.jit.utils import override_jit_cuda_arch

    with override_jit_cuda_arch(10, 7, "a"):
        args = make_cpp_args(threads, tokens, ring, min_blocks)
        a = _b(bool(use_async))
        return load_jit(
            "gdn_prefill_conv_strip_v3",
            *args,
            str(int(use_async)),
            str(int(unroll)),
            str(int(l2)),
            str(int(ftz)),
            cuda_files=[_source_path()],
            cuda_wrappers=[
                (f"run_{int(silu)}{int(bias)}",
                 f"GdnPrefillConvStripV3<{args}, {a}, {unroll}, {_b(silu)}, {_b(bias)}, {_b(l2)}, {_b(ftz)}>::run")
                for silu in (False, True)
                for bias in (False, True)
            ],
        )


def warmup(threads: int, tokens: int, ring: int, min_blocks: int, use_async: int = 0, unroll: int = 8,
           l2: bool = False, ftz: bool = True) -> None:
    _jit_module(threads, tokens, ring, min_blocks, use_async, unroll, l2, ftz)


def conv_split_qkv(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    conv_states: torch.Tensor,
    query_start_loc: torch.Tensor,
    max_seq_len: int,
    q_dim: int,
    k_dim: int,
    cache_indices: Optional[torch.Tensor],
    has_initial_state: Optional[torch.Tensor],
    silu: bool,
    pad_slot_id: int,
    threads: int,
    tokens: int,
    ring: int,
    min_blocks: int,
    use_async: int = 0,
    unroll: int = 8,
    l2_eps: Optional[float] = None,
    ftz: bool = True,
) -> torch.Tensor:
    """gdn_prefill_conv_strip_v2.conv_split_qkv's output, bit for bit (same arguments; ring / min_blocks
    replace unroll)."""
    out = torch.empty(x.numel(), dtype=x.dtype, device=x.device)
    module = _jit_module(threads, tokens, ring, min_blocks, use_async, unroll, l2_eps is not None, ftz)
    fn = getattr(module, f"run_{int(silu)}{int(bias is not None)}")
    fn(
        x,
        weight,
        bias if bias is not None else weight,
        conv_states,
        cache_indices if cache_indices is not None else query_start_loc,
        has_initial_state if has_initial_state is not None else query_start_loc,
        query_start_loc,
        out,
        int(max_seq_len),
        int(q_dim),
        int(q_dim + k_dim),
        int(cache_indices is not None),
        int(has_initial_state is not None),
        int(pad_slot_id),
        float(l2_eps if l2_eps is not None else 0.0),
    )
    return out
