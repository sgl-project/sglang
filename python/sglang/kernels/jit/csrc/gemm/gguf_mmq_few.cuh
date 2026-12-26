// SPDX-License-Identifier: MIT
// Adapted from ggml-org/llama.cpp b79696f1f556cb30b0c184838115007d929baca8
// ggml/src/ggml-cuda/{mmq-few.cu,quantize.cu,mmq-load-tiles.cuh,vecdotq.cuh,mma.cuh}.
// FP16, BF16 or FP32 input/output, dense 2-D tensors, no allocation padding or PDL required.
/*
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

#pragma once
#include <sgl_kernel/once.h>
#include <sgl_kernel/quantization/gguf/ggml-common.h>
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/ptx/async.cuh>

#include <type_traits>

namespace sglang {
namespace device::gguf::ptx {
struct Accumulator {
  int x[4];
};

SGL_DEVICE Accumulator mma_m16n8k32_s8(const int (&lo)[2], const int (&hi)[2], int2 b) {
  Accumulator d;
  asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};"
      : "=r"(d.x[0]), "=r"(d.x[1]), "=r"(d.x[2]), "=r"(d.x[3])
      : "r"(lo[0]), "r"(lo[1]), "r"(hi[0]), "r"(hi[1]), "r"(b.x), "r"(b.y));
  return d;
}

SGL_DEVICE Accumulator mma_m16n8k16_s8(const int (&a)[2], int b) {
  Accumulator d;
  asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {0,0,0,0};"
      : "=r"(d.x[0]), "=r"(d.x[1]), "=r"(d.x[2]), "=r"(d.x[3])
      : "r"(a[0]), "r"(a[1]), "r"(b));
  return d;
}
SGL_DEVICE void prefetch_global_l2(uintptr_t address) {
  asm volatile("prefetch.global.L2 [%0];" : : "l"(address));
}
SGL_DEVICE void cp_async_commit_group() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int n>
SGL_DEVICE void cp_async_wait_group() {
  asm volatile("cp.async.wait_group %0;" ::"n"(n) : "memory");
}
}  // namespace device::gguf::ptx

namespace gguf::few {
constexpr int MMQ_FEW_NCOLS = 8;
// Four int4 per lane for codes, then 16 int4 for scales or (scale, sum) pairs.
constexpr int MMQ_FEW_Q8_1_INT4 = 4 * WARP_SIZE + 16;
enum ggml_type {
  GGML_TYPE_Q8_0 = 8,
  GGML_TYPE_Q3_K = 11,
  GGML_TYPE_Q4_K = 12,
  GGML_TYPE_Q5_K = 13,
  GGML_TYPE_Q6_K = 14,
  GGML_TYPE_IQ3_S = 21,
  GGML_TYPE_IQ4_NL = 20,
  GGML_TYPE_IQ4_XS = 23
};
enum mmq_q8_1_ds_layout { MMQ_Q8_1_DS_LAYOUT_D4, MMQ_Q8_1_DS_LAYOUT_DS4 };
// Few-row MMQ: int8 MMA mat-mul for 2-24 src1 columns. A CUDA block has 16 src0 rows (32 for 2 column groups on large
// matrices). Its warps split K in units of 256 values and copy raw src0 rows into their own cp.async ring, src1 is
// quantized to the MMA fragment layout.

static constexpr int MMQ_FEW_MAX_NCG = 3;  // max. number of column groups
static constexpr int MMQ_FEW_NROWS = 16;   // src0 rows of one MMA tile
static constexpr int MMQ_FEW_NWARPS = 4;

SGL_DEVICE_HOST constexpr int mmq_few_unit_size(ggml_type type) {
  switch (type) {
    case GGML_TYPE_Q8_0:
      return 8 * sizeof(block_q8_0);
    case GGML_TYPE_Q3_K:
      return sizeof(block_q3_K);
    case GGML_TYPE_Q4_K:
      return sizeof(block_q4_K);
    case GGML_TYPE_Q5_K:
      return sizeof(block_q5_K);
    case GGML_TYPE_Q6_K:
      return sizeof(block_q6_K);
    case GGML_TYPE_IQ3_S:
      return sizeof(block_iq3_s);
    case GGML_TYPE_IQ4_NL:
      return 8 * sizeof(block_iq4_nl);
    case GGML_TYPE_IQ4_XS:
      return sizeof(block_iq4_xs);
  }
  return 0;
}
// Q4_K and Q5_K also need the src1 sums for their mins.
SGL_DEVICE_HOST constexpr mmq_q8_1_ds_layout mmq_few_ds_layout(const ggml_type type) {
  return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ? MMQ_Q8_1_DS_LAYOUT_DS4 : MMQ_Q8_1_DS_LAYOUT_D4;
}

// Units of 256 values per ring stage: 1 for Q6_K, 3 column groups (fewer free registers) and 32-row tiles (2 blocks per
// SM), else 2.
SGL_DEVICE_HOST constexpr int mmq_few_nunits_stage(const ggml_type type, const int ncg, const int nmt) {
  return type == GGML_TYPE_Q6_K || ncg > 2 || nmt > 1 ? 1 : 2;
}

// A third ring stage only makes Q6_K faster, the other types get slower on large matrices.
SGL_DEVICE_HOST constexpr int mmq_few_nstages(const ggml_type type) {
  return type == GGML_TYPE_Q6_K ? 3 : 2;
}

// The src0 data of a ring stage does not fill whole 16 byte chunks, it is copied from the preceding 16 byte boundary.
SGL_DEVICE_HOST constexpr bool mmq_few_unaligned(const ggml_type type, const int nunits_stage) {
  return (nunits_stage * mmq_few_unit_size(type)) % 16 != 0;
}

// for unaligned data the max. over the 8 possible start offsets
SGL_DEVICE_HOST constexpr int mmq_few_nchunks(const ggml_type type, const int nunits_stage) {
  const int nbytes = nunits_stage * mmq_few_unit_size(type);
  return mmq_few_unaligned(type, nunits_stage) ? (14 + nbytes + 15) / 16 : nbytes / 16;
}

// Unaligned rows are padded to an odd number of 16 byte chunks against bank conflicts, for aligned rows the padding
// costs more than it saves.
SGL_DEVICE_HOST constexpr int mmq_few_sram_stride(const ggml_type type, const int nunits_stage) {
  const int nchunks = mmq_few_nchunks(type, nunits_stage);
  return mmq_few_unaligned(type, nunits_stage) && nchunks % 2 == 0 ? 16 * (nchunks + 1) : 16 * nchunks;
}

SGL_DEVICE_HOST constexpr int mmq_few_nbytes_shared(const ggml_type type, const int ncg, const int nmt) {
  return MMQ_FEW_NWARPS * mmq_few_nstages(type) * nmt * MMQ_FEW_NROWS *
         mmq_few_sram_stride(type, mmq_few_nunits_stage(type, ncg, nmt));
}

SGL_DEVICE int get_int_b2(const void* x, const int& i32) {
  const uint16_t* x16 = (const uint16_t*)x;  // assume at least 2 byte alignment

  int x32 = x16[2 * i32 + 0] << 0;
  x32 |= x16[2 * i32 + 1] << 16;

  return x32;
}

SGL_DEVICE int get_int_b4(const void* x, const int& i32) {
  return ((const int*)x)[i32];  // assume at least 4 byte alignment
}

SGL_DEVICE int unpack_scales_q3_K(const uint8_t* scales, const int ksc) {
  const int sc_low = (get_int_b2(scales, ksc % 2) >> (4 * (ksc / 2))) & 0x0F0F0F0F;
  const int sc_high = ((get_int_b2(scales, 2) >> (2 * ksc)) << 4) & 0x30303030;
  return __vsub4(sc_low | sc_high, 0x20202020);
}

SGL_DEVICE int unpack_scales_q45_K(const int* scales, const int ksc) {
  // scale arrangement after the following two lines:
  //   - ksc == 0: sc0, sc1, sc2, sc3
  //   - ksc == 1: sc4, sc5, sc6, sc7
  //   - ksc == 2:  m0,  m1,  m2,  m3
  //   - ksc == 3:  m4,  m5,  m6,  m7
  return ((scales[(ksc % 2) + (ksc != 0)] >> (4 * (ksc & (ksc / 2)))) & 0x0F0F0F0F) |  // lower 4 bits
         ((scales[ksc / 2] >> (2 * (ksc % 2))) & 0x30303030);                          // upper 2 bits
}

SGL_DEVICE int2 get_int_from_table_16(uint32_t q4, const int8_t* table) {
  uint32_t table32[4];
  __builtin_memcpy(table32, table, sizeof(table32));
  // Use the high bit of each nibble to select between two 8-entry lookups.
  // Then, call __byte_perm again to select from the low and high bytes based on the fourth bit.
  uint32_t tmp[2];
  const uint32_t low_high_selection_indices = (0x32103210 | ((q4 & 0x88888888) >> 1));
#pragma unroll
  for (uint32_t i = 0; i < 2; ++i) {
    const uint32_t shift = 16 * i;

    const uint32_t low = __byte_perm(table32[0], table32[1], q4 >> shift);
    const uint32_t high = __byte_perm(table32[2], table32[3], q4 >> shift);
    tmp[i] = __byte_perm(low, high, low_high_selection_indices >> shift);
  }

  // tmp contains the bytes from table in the same order as the 4 bit indices in q4.
  // However, for the result we need ints with all even/odd 4 bit indices in q4.
  // Therefore, 2 more calls to __byte_perm to put the bytes in the correct order.
  return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}

// SGLang's packed IQ3_S grid uses the upper six bits of each byte.
SGL_DEVICE int iq3_grid(int index) {
  return (iq3xs_grid[index] >> 2) & 0x3f3f3f3f;
}
// The src1 fragments of a lane for one unit of 256 values, see quantize.cuh.
struct mmq_few_y_frag {
  int4 qs[4];
  int4 ds[4];
};

SGL_DEVICE void mmq_few_load_y(mmq_few_y_frag& yf, const int4* y) {
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    yf.qs[j] = y[j * WARP_SIZE + threadIdx.x];
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    yf.ds[j] = y[4 * WARP_SIZE + 4 * (threadIdx.x % 4) + j];
  }
}

SGL_DEVICE int2 mmq_few_get_b(const mmq_few_y_frag& yf, const int s) {
  const int4 q = yf.qs[s / 2];
  return s % 2 == 0 ? make_int2(q.x, q.y) : make_int2(q.z, q.w);
}

template <mmq_q8_1_ds_layout ds_layout>
SGL_DEVICE float2 mmq_few_get_d(const mmq_few_y_frag& yf, const int s) {
  if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
    const float* d = (const float*)&yf.ds[s / 2];
    return make_float2(d[2 * (s % 2) + 0], d[2 * (s % 2) + 1]);
  } else {
    const half2* ds = (const half2*)&yf.ds[s / 2];
    return make_float2(__low2float(ds[2 * (s % 2) + 0]), __low2float(ds[2 * (s % 2) + 1]));
  }
}

SGL_DEVICE float2 mmq_few_get_sum(const mmq_few_y_frag& yf, const int s) {
  const half2* ds = (const half2*)&yf.ds[s / 2];
  return make_float2(__high2float(ds[2 * (s % 2) + 0]), __high2float(ds[2 * (s % 2) + 1]));
}

// sum_d += d * (C * ls) of sub-block s for all column groups, ls are the src0 row scales
template <ggml_type type, int ncg, typename scale_t>
SGL_DEVICE void mmq_few_mma_add(
    const int (&lo)[2],
    const int (&hi)[2],
    const scale_t (&ls)[2],
    const mmq_few_y_frag (&yf)[ncg],
    const int s,
    float (&sum_d)[ncg][4]) {
#pragma unroll
  for (int c = 0; c < ncg; ++c) {
    const auto C = device::gguf::ptx::mma_m16n8k32_s8(lo, hi, mmq_few_get_b(yf[c], s));

    const float2 d = mmq_few_get_d<mmq_few_ds_layout(type)>(yf[c], s);
    sum_d[c][0] += d.x * float(C.x[0] * ls[0]);
    sum_d[c][1] += d.y * float(C.x[1] * ls[0]);
    sum_d[c][2] += d.x * float(C.x[2] * ls[1]);
    sum_d[c][3] += d.y * float(C.x[3] * ls[1]);
  }
}

// Same with one k=16 MMA per half of sub-block s, the int8 scales of the halves are bytes 0 and 1 of sc[r].
template <ggml_type type, int ncg>
SGL_DEVICE void mmq_few_mma_k16_add(
    const int (&lo)[2],
    const int (&hi)[2],
    const int (&sc)[2],
    const mmq_few_y_frag (&yf)[ncg],
    const int s,
    float (&sum_d)[ncg][4]) {
  const int sc_lo[2] = {(int8_t)sc[0], (int8_t)sc[1]};
  const int sc_hi[2] = {(int8_t)(sc[0] >> 8), (int8_t)(sc[1] >> 8)};
#pragma unroll
  for (int c = 0; c < ncg; ++c) {
    const int2 b = mmq_few_get_b(yf[c], s);
    const auto C_lo = device::gguf::ptx::mma_m16n8k16_s8(lo, b.x);
    const auto C_hi = device::gguf::ptx::mma_m16n8k16_s8(hi, b.y);

    const float2 d = mmq_few_get_d<mmq_few_ds_layout(type)>(yf[c], s);
    sum_d[c][0] += d.x * float(C_lo.x[0] * sc_lo[0] + C_hi.x[0] * sc_hi[0]);
    sum_d[c][1] += d.y * float(C_lo.x[1] * sc_lo[0] + C_hi.x[1] * sc_hi[0]);
    sum_d[c][2] += d.x * float(C_lo.x[2] * sc_lo[1] + C_hi.x[2] * sc_hi[1]);
    sum_d[c][3] += d.y * float(C_lo.x[3] * sc_lo[1] + C_hi.x[3] * sc_hi[1]);
  }
}

template <int ncg>
SGL_DEVICE void mmq_few_add_scaled(float (&sum)[ncg][4], const float (&d)[2], const float (&sum_d)[ncg][4]) {
#pragma unroll
  for (int c = 0; c < ncg; ++c) {
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      sum[c][l] += d[l / 2] * sum_d[c][l];
    }
  }
}

// vec_dot: one unit of 256 values of the 16 rows of a warp, x[0] and x[1] are the rows g and g+8 of lane (g, t).
// The lane decodes the values [4t, 4t + 4) and [16 + 4t, 16 + 4t + 4) of each sub-block, its A fragments.

template <ggml_type type, int ncg>
SGL_DEVICE void
mmq_few_vec_dot_q45_K(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
  using block_t = std::conditional_t<type == GGML_TYPE_Q4_K, block_q4_K, block_q5_K>;
  const int t = threadIdx.x % 4;

  int qs[2][4][2];
  [[maybe_unused]] int qh[2][2];  // Q5_K: bit s holds the high bit of sub-block s
  int sc[2][2];
  int mn[2][2];
  float d[2];
  float dmin[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const block_t* bx = (const block_t*)x[r];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      qs[r][j][0] = get_int_b4(bx->qs + 32 * j, t);
      qs[r][j][1] = get_int_b4(bx->qs + 32 * j + 16, t);
    }
    if constexpr (type == GGML_TYPE_Q5_K) {
      qh[r][0] = get_int_b4(bx->qh, t);
      qh[r][1] = get_int_b4(bx->qh + 16, t);
    }
    const int4 hdr = *(const int4*)bx;  // dm and the 12 scale bytes
    const int scales[3] = {hdr.y, hdr.z, hdr.w};
    sc[r][0] = unpack_scales_q45_K(scales, 0);
    sc[r][1] = unpack_scales_q45_K(scales, 1);
    mn[r][0] = unpack_scales_q45_K(scales, 2);
    mn[r][1] = unpack_scales_q45_K(scales, 3);
    const float2 dm = __half22float2(bx->dm);
    d[r] = dm.x;
    dmin[r] = dm.y;
  }

  float sum_d[ncg][4] = {{0.0f}};
  float sum_m[ncg][4] = {{0.0f}};
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int j = s / 2;
    const int shift = 4 * (s % 2);
    int lo[2];
    int hi[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      lo[r] = (qs[r][j][0] >> shift) & 0x0F0F0F0F;
      hi[r] = (qs[r][j][1] >> shift) & 0x0F0F0F0F;
      if constexpr (type == GGML_TYPE_Q5_K) {
        lo[r] |= ((qh[r][0] >> s) & 0x01010101) << 4;
        hi[r] |= ((qh[r][1] >> s) & 0x01010101) << 4;
      }
    }
    const int ls[2] = {(sc[0][s / 4] >> (8 * (s % 4))) & 0xFF, (sc[1][s / 4] >> (8 * (s % 4))) & 0xFF};
    const float m0 = (mn[0][s / 4] >> (8 * (s % 4))) & 0xFF;
    const float m1 = (mn[1][s / 4] >> (8 * (s % 4))) & 0xFF;
    mmq_few_mma_add<type>(lo, hi, ls, yf, s, sum_d);
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
      const float2 sm = mmq_few_get_sum(yf[c], s);
      sum_m[c][0] += m0 * sm.x;
      sum_m[c][1] += m0 * sm.y;
      sum_m[c][2] += m1 * sm.x;
      sum_m[c][3] += m1 * sm.y;
    }
  }
#pragma unroll
  for (int c = 0; c < ncg; ++c) {
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      sum[c][l] += d[l / 2] * sum_d[c][l] - dmin[l / 2] * sum_m[c][l];
    }
  }
}

// Q6_K and Q3_K have a scale per 16 values: one k=16 MMA per half of a sub-block.
template <int ncg>
SGL_DEVICE void mmq_few_vec_dot_q6_K(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
  const int t = threadIdx.x % 4;

  float d[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    d[r] = __half2float(((const block_q6_K*)x[r])->d);
  }

  float sum_d[ncg][4] = {{0.0f}};
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    int ql[2][2][2];  // [row][ql offset 0 or 32][lo or hi]
    int qh[2][2];
    int sc[2][2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const block_q6_K* bx = (const block_q6_K*)x[r];
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        ql[r][k][0] = get_int_b2(bx->ql + 64 * n + 32 * k, t);
        ql[r][k][1] = get_int_b2(bx->ql + 64 * n + 32 * k + 16, t);
      }
      qh[r][0] = get_int_b2(bx->qh + 32 * n, t);
      qh[r][1] = get_int_b2(bx->qh + 32 * n + 16, t);
      sc[r][0] = get_int_b2(bx->scales + 8 * n, 0);
      sc[r][1] = get_int_b2(bx->scales + 8 * n, 1);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int s = 4 * n + j;
      int lo[2];
      int hi[2];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        lo[r] = __vsub4(
            ((ql[r][j % 2][0] >> (4 * (j / 2))) & 0x0F0F0F0F) | (((qh[r][0] >> (2 * j)) & 0x03030303) << 4),
            0x20202020);
        hi[r] = __vsub4(
            ((ql[r][j % 2][1] >> (4 * (j / 2))) & 0x0F0F0F0F) | (((qh[r][1] >> (2 * j)) & 0x03030303) << 4),
            0x20202020);
      }
      const int sc_s[2] = {sc[0][j / 2] >> (16 * (j % 2)), sc[1][j / 2] >> (16 * (j % 2))};  // scales 2s and 2s+1
      mmq_few_mma_k16_add<GGML_TYPE_Q6_K>(lo, hi, sc_s, yf, s, sum_d);
    }
  }
  mmq_few_add_scaled(sum, d, sum_d);
}

template <int ncg>
SGL_DEVICE void mmq_few_vec_dot_q3_K(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
  const int t = threadIdx.x % 4;

  int hm[2][2];
  int sc[2][4];  // the 16 scales of a row as int8, minus 32
  float d[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const block_q3_K* bx = (const block_q3_K*)x[r];
    hm[r][0] = ~get_int_b2(bx->hmask, t);  // a set bit means that 4 is subtracted
    hm[r][1] = ~get_int_b2(bx->hmask + 16, t);
#pragma unroll
    for (int ksc = 0; ksc < 4; ++ksc) {
      sc[r][ksc] = unpack_scales_q3_K(bx->scales, ksc);
    }
    d[r] = __half2float(bx->d);
  }

  float sum_d[ncg][4] = {{0.0f}};
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    int qs[2][2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const block_q3_K* bx = (const block_q3_K*)x[r];
      qs[r][0] = get_int_b2(bx->qs + 32 * n, t);
      qs[r][1] = get_int_b2(bx->qs + 32 * n + 16, t);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int s = 4 * n + j;
      int lo[2];
      int hi[2];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        lo[r] = __vsub4((qs[r][0] >> (2 * j)) & 0x03030303, ((hm[r][0] >> s) & 0x01010101) << 2);
        hi[r] = __vsub4((qs[r][1] >> (2 * j)) & 0x03030303, ((hm[r][1] >> s) & 0x01010101) << 2);
      }
      const int sc_s[2] = {sc[0][s / 2] >> (16 * (s % 2)), sc[1][s / 2] >> (16 * (s % 2))};  // scales 2s and 2s+1
      mmq_few_mma_k16_add<GGML_TYPE_Q3_K>(lo, hi, sc_s, yf, s, sum_d);
    }
  }
  mmq_few_add_scaled(sum, d, sum_d);
}

template <int ncg>
SGL_DEVICE void
mmq_few_vec_dot_iq4_xs(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
  const int t = threadIdx.x % 4;

  float d[2];
  int scales_h[2];
  int scales_l[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const block_iq4_xs* bx = (const block_iq4_xs*)x[r];
    d[r] = __half2float(bx->d);
    scales_h[r] = bx->scales_h;
    scales_l[r] = get_int_b4(bx->scales_l, 0);
  }

  float sum_d[ncg][4] = {{0.0f}};
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    int lo[2];
    int hi[2];
    int ls[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const block_iq4_xs* bx = (const block_iq4_xs*)x[r];
      const int2 v = get_int_from_table_16(get_int_b4(bx->qs + 16 * s, t), kvalues_iq4nl);
      lo[r] = v.x;
      hi[r] = v.y;
      ls[r] = (((scales_l[r] >> (4 * s)) & 0x0F) | (((scales_h[r] >> (2 * s)) & 0x03) << 4)) - 32;
    }
    mmq_few_mma_add<GGML_TYPE_IQ4_XS>(lo, hi, ls, yf, s, sum_d);
  }
  mmq_few_add_scaled(sum, d, sum_d);
}

// Q8_0 and IQ4_NL have a block with its own scale per 32 values.
template <ggml_type type, int ncg>
SGL_DEVICE void
mmq_few_vec_dot_q8_0_iq4_nl(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
  const int t = threadIdx.x % 4;

#pragma unroll
  for (int s = 0; s < 8; ++s) {
    int lo[2];
    int hi[2];
    float d[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      if constexpr (type == GGML_TYPE_Q8_0) {
        const block_q8_0* bx = (const block_q8_0*)x[r] + s;
        lo[r] = get_int_b2(bx->qs, t);
        hi[r] = get_int_b2(bx->qs + 16, t);
        d[r] = __half2float(bx->d);
      } else {
        const block_iq4_nl* bx = (const block_iq4_nl*)x[r] + s;
        const int2 v = get_int_from_table_16(get_int_b2(bx->qs, t), kvalues_iq4nl);
        lo[r] = v.x;
        hi[r] = v.y;
        d[r] = __half2float(bx->d);
      }
    }
    mmq_few_mma_add<type>(lo, hi, d, yf, s, sum);
  }
}

template <int ncg>
SGL_DEVICE void
mmq_few_vec_dot_iq3_s(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
  const int t = threadIdx.x % 4;

  float d[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    d[r] = __half2float(((const block_iq3_s*)x[r])->d);
  }

  float sum_d[ncg][4] = {{0.0f}};
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    int lo[2];
    int hi[2];
    int ls[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const block_iq3_s* bx = (const block_iq3_s*)x[r];
      const int qh = bx->qh[s];
      // the values [4k, 4k + 4) of a sub-block come from grid entry k, with the signs in bits 4*(k%2) of byte k/2
      const int k_lo = t;
      const int k_hi = 4 + t;
      const int grid_lo = iq3_grid(bx->qs[8 * s + k_lo] | (((qh >> k_lo) & 1) << 8));
      const int grid_hi = iq3_grid(bx->qs[8 * s + k_hi] | (((qh >> k_hi) & 1) << 8));
      const int sign_lo = (bx->signs[4 * s + k_lo / 2] >> (4 * (k_lo % 2))) & 0x0F;
      const int sign_hi = (bx->signs[4 * s + k_hi / 2] >> (4 * (k_hi % 2))) & 0x0F;
      const int mask_lo = __vcmpne4(((sign_lo & 0x03) << 7) | ((sign_lo & 0x0C) << 21), 0x00000000);
      const int mask_hi = __vcmpne4(((sign_hi & 0x03) << 7) | ((sign_hi & 0x0C) << 21), 0x00000000);
      lo[r] = __vsub4(grid_lo ^ mask_lo, mask_lo);
      hi[r] = __vsub4(grid_hi ^ mask_hi, mask_hi);
      ls[r] = 1 + 2 * ((bx->scales[s / 2] >> (4 * (s % 2))) & 0x0F);
    }
    mmq_few_mma_add<GGML_TYPE_IQ3_S>(lo, hi, ls, yf, s, sum_d);
  }
  mmq_few_add_scaled(sum, d, sum_d);
}

template <ggml_type type, int ncg>
SGL_DEVICE void mmq_few_vec_dot(const char* const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
  if constexpr (type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ4_NL) {
    mmq_few_vec_dot_q8_0_iq4_nl<type, ncg>(x, yf, sum);
  } else if constexpr (type == GGML_TYPE_Q3_K) {
    mmq_few_vec_dot_q3_K<ncg>(x, yf, sum);
  } else if constexpr (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
    mmq_few_vec_dot_q45_K<type, ncg>(x, yf, sum);
  } else if constexpr (type == GGML_TYPE_Q6_K) {
    mmq_few_vec_dot_q6_K<ncg>(x, yf, sum);
  } else if constexpr (type == GGML_TYPE_IQ3_S) {
    mmq_few_vec_dot_iq3_s<ncg>(x, yf, sum);
  } else if constexpr (type == GGML_TYPE_IQ4_XS) {
    mmq_few_vec_dot_iq4_xs<ncg>(x, yf, sum);
  } else {
    static_assert(mmq_few_unit_size(type) == 0, "unsupported type");
  }
}

template <typename T, ggml_type type, int ncg, int nmt>
__launch_bounds__(128, 1) static __global__ void mul_mat_q_few(
    const char* __restrict__ x,
    const int4* __restrict__ y,
    T* __restrict__ dst,
    int nunits,
    int nrows_x,
    int ncols_dst,
    int64_t stride_row_x) {
  constexpr int nwarps = MMQ_FEW_NWARPS;
  constexpr int warp_size = device::kWarpThreads;
  static_assert(warp_size == WARP_SIZE, "unsupported warp size");

  constexpr int unit_size = mmq_few_unit_size(type);
  constexpr int nrows = nmt * MMQ_FEW_NROWS;
  constexpr int nunits_stage = mmq_few_nunits_stage(type, ncg, nmt);
  constexpr int nstages = mmq_few_nstages(type);
  constexpr bool unaligned = mmq_few_unaligned(type, nunits_stage);
  constexpr int nchunks = mmq_few_nchunks(type, nunits_stage);
  constexpr int sram_stride = mmq_few_sram_stride(type, nunits_stage);
  constexpr int nbytes_stage = nrows * sram_stride;
  constexpr int ncopies = nrows * nchunks;
  static_assert(unit_size > 0, "unsupported type");

  extern __shared__ __align__(16) char data_mmq_few[];
  char* ring = data_mmq_few + threadIdx.y * nstages * nbytes_stage;

  const int row0 = blockIdx.x * nrows;

  // Whole stages only. Both ends of the packed tensor are 16-byte aligned,
  // so rounding a stage outwards never reads beyond the allocation.
  auto load_stage = [&](const int stage, const int iu0) {
    const unsigned int dst_stage = __cvta_generic_to_shared(ring + stage * nbytes_stage);
#pragma unroll
    for (int c0 = 0; c0 < ncopies; c0 += warp_size) {
      const int c = c0 + threadIdx.x;
      const int i = c / nchunks;
      const int ic = c % nchunks;
      if (ncopies % warp_size == 0 || c < ncopies) {
        const int row = min(row0 + i, nrows_x - 1);
        const char* src = x + int64_t(row) * stride_row_x + int64_t(iu0) * unit_size;
        if constexpr (unaligned) {
          const int off = (uintptr_t)src % 16;
          if (16 * ic < off + nunits_stage * unit_size) {
            device::ptx::cp_async_16B(dst_stage + i * sram_stride + 16 * ic, src - off + 16 * ic);
          }
        } else {
          device::ptx::cp_async_16B(dst_stage + i * sram_stride + 16 * ic, src + 16 * ic);
        }
      }
    }
  };

  // offsets of the rows of this lane from their 16 byte boundary
  int off_row[2 * nmt] = {0};
  if constexpr (unaligned) {
#pragma unroll
    for (int r = 0; r < 2 * nmt; ++r) {
      const int row = min(row0 + int(threadIdx.x) / 4 + 8 * r, nrows_x - 1);
      off_row[r] = (uintptr_t)(x + int64_t(row) * stride_row_x) % 16;
    }
  }

#if __CUDA_ARCH__ == 1210
  // DGX Spark benefits from fetching contiguous cache lines ahead of the short stage copies.
  const int tid = threadIdx.y * warp_size + threadIdx.x;
  const auto begin = reinterpret_cast<uintptr_t>(x + int64_t(row0) * stride_row_x);
  const auto end = begin + min(nrows, nrows_x - row0) * stride_row_x;
  for (uintptr_t p = (begin & ~uintptr_t(127)) + 128 * tid; p < end; p += 128 * nwarps * warp_size) {
    device::gguf::ptx::prefetch_global_l2(p);
  }
#endif

  const int iu_step = nunits_stage * nwarps;

#pragma unroll
  for (int stage = 0; stage < nstages - 1; ++stage) {
    const int iu0 = nunits_stage * threadIdx.y + stage * iu_step;
    if (iu0 < nunits) {
      load_stage(stage, iu0);
    }
    device::gguf::ptx::cp_async_commit_group();
  }
  auto load_y = [&](mmq_few_y_frag(&yf)[ncg], const int iu) {
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
      mmq_few_load_y(yf[c], y + (int64_t(iu) * ncg + c) * MMQ_FEW_Q8_1_INT4);
    }
  };

  // The next src1 fragments are loaded right after the MMAs that use the current ones, an earlier load is slower.
  mmq_few_y_frag yf[nunits_stage][ncg];
  if (nunits_stage * threadIdx.y < nunits) {
#pragma unroll
    for (int k = 0; k < nunits_stage; ++k) {
      load_y(yf[k], nunits_stage * threadIdx.y + k);
    }
  }

  float sum[nmt][ncg][4] = {{{0.0f}}};

  for (int iter = 0, iu0 = nunits_stage * threadIdx.y; iu0 < nunits; ++iter, iu0 += iu_step) {
    const int iu_load = iu0 + (nstages - 1) * iu_step;
    if (iu_load < nunits) {
      load_stage((iter + nstages - 1) % nstages, iu_load);
    }
    device::gguf::ptx::cp_async_commit_group();

    const bool has_next = iu0 + iu_step < nunits;

    device::gguf::ptx::cp_async_wait_group<nstages - 1>();
    __syncwarp();

    const char* xs = ring + (iter % nstages) * nbytes_stage;
    const int off_stage = unaligned ? (iu0 * unit_size) % 16 : 0;
#pragma unroll
    for (int k = 0; k < nunits_stage; ++k) {
#pragma unroll
      for (int m = 0; m < nmt; ++m) {
        const char* const xr[2] = {
            xs + (MMQ_FEW_NROWS * m + threadIdx.x / 4 + 0) * sram_stride + (off_row[2 * m + 0] + off_stage) % 16 +
                k * unit_size,
            xs + (MMQ_FEW_NROWS * m + threadIdx.x / 4 + 8) * sram_stride + (off_row[2 * m + 1] + off_stage) % 16 +
                k * unit_size,
        };
        mmq_few_vec_dot<type, ncg>(xr, yf[k], sum[m]);
      }
      if (has_next) {
        load_y(yf[k], iu0 + iu_step + k);
      }
    }

    __syncwarp();  // the stage is overwritten in the next iteration
  }
  device::ptx::cp_async_wait_all();

  // reduce the sums over the warps as one flat array
  constexpr int nsum = nmt * ncg * 4;
  float* sum_flat = &sum[0][0][0];

  float* buf_sum = (float*)data_mmq_few;
  __syncthreads();
  if (threadIdx.y > 0) {
#pragma unroll
    for (int i = 0; i < nsum; ++i) {
      buf_sum[((threadIdx.y - 1) * nsum + i) * warp_size + threadIdx.x] = sum_flat[i];
    }
  }
  __syncthreads();
  if (threadIdx.y > 0) {
    return;
  }
#pragma unroll
  for (int w = 0; w < nwarps - 1; ++w) {
#pragma unroll
    for (int i = 0; i < nsum; ++i) {
      sum_flat[i] += buf_sum[(w * nsum + i) * warp_size + threadIdx.x];
    }
  }

#pragma unroll
  for (int m = 0; m < nmt; ++m) {
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
#pragma unroll
      for (int l = 0; l < 4; ++l) {
        const int i = row0 + MMQ_FEW_NROWS * m + int(threadIdx.x) / 4 + 8 * (l / 2);
        const int j = c * MMQ_FEW_NCOLS + 2 * (threadIdx.x % 4) + l % 2;
        if (i < nrows_x && j < ncols_dst) {
          dst[int64_t(j) * nrows_x + i] = static_cast<T>(sum[m][c][l]);
        }
      }
    }
  }
}

template <typename T, mmq_q8_1_ds_layout ds_layout>
static __global__ void quantize_mmq_few_q8_1(const T* __restrict__ x, int4* __restrict__ vy, int ne00, int ne1) {
  const int i0 = (blockDim.x * blockIdx.y + threadIdx.x) * 4;
  // K is a multiple of 256, so only whole warps exit.
  if (i0 >= ne00) return;
  float4 xi = make_float4(0, 0, 0, 0);
  if (int(blockIdx.x) < ne1) {
    const auto* v = x + int64_t(blockIdx.x) * ne00 + i0;
    xi = make_float4(
        static_cast<float>(v[0]), static_cast<float>(v[1]), static_cast<float>(v[2]), static_cast<float>(v[3]));
  }
  // the 32 values of a sub-block are held by 8 threads
  float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
#pragma unroll
  for (int mask = 4; mask; mask /= 2)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, mask));

  const float d_inv = amax > 0 ? 127.0f / amax : 0;
  char4 q;
  q.x = roundf(xi.x * d_inv);
  q.y = roundf(xi.y * d_inv);
  q.z = roundf(xi.z * d_inv);
  q.w = roundf(xi.w * d_inv);
  const float d = amax > 0 ? 1.0f / d_inv : 0;

  // Weight offsets multiply the reconstructed Q8_1 sum, one per 32 values.
  float sum = float(q.x + q.y + q.z + q.w);
  if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
#pragma unroll
    for (int mask = 4; mask; mask /= 2)
      sum += __shfl_xor_sync(0xffffffff, sum, mask);
    sum *= d;
  }
  const int s = i0 % QK_K / QK8_1;           // sub-block
  const int k = i0 % QK8_1;                  // first value in sub-block
  const int g = blockIdx.x % MMQ_FEW_NCOLS;  // column in group
  int4* yg = vy + ((i0 / QK_K) * (gridDim.x / MMQ_FEW_NCOLS) + blockIdx.x / MMQ_FEW_NCOLS) * MMQ_FEW_Q8_1_INT4;
  ((int*)(yg + (s / 2) * WARP_SIZE + 4 * g + (k % 16) / 4))[2 * (s % 2) + k / 16] = *(const int*)&q;
  if (k == 0) {
    int4* ds = yg + 4 * WARP_SIZE + 4 * (g / 2) + s / 2;
    if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
      ((float*)ds)[2 * (s % 2) + g % 2] = d;
    } else {
      ((half2*)ds)[2 * (s % 2) + g % 2] = make_half2(d, sum);
    }
  }
}

}  // namespace gguf::few

/// Project activation rows against a packed GGUF matrix using groups of eight MMA columns.
template <typename T, int format, int groups, int tiles>
void gguf_mmq_few(
    tvm::ffi::TensorView x, tvm::ffi::TensorView weight, tvm::ffi::TensorView out, tvm::ffi::TensorView scratch) {
  using namespace host;
  using namespace gguf::few;
  constexpr auto type = static_cast<ggml_type>(format);
  constexpr int bytes = mmq_few_unit_size(type);
  constexpr int rows = MMQ_FEW_NROWS * tiles;
  constexpr int shared = mmq_few_nbytes_shared(type, groups, tiles);
  static_assert(groups >= 1 && groups <= MMQ_FEW_MAX_NCG);
  static_assert(tiles == 1 || (tiles == 2 && groups == 2));
  static_assert(bytes > 0 && shared <= 68 * 1024);
  auto device = SymbolicDevice{};
  TensorMatcher({-1, -1}).with_dtype<T>().template with_device<kDLGPU>(device).verify(x);
  const int64_t m = x.size(0), k = x.size(1);
  CHECK_HOST(
      m >= 2 && (m + 7) / 8 == groups && k >= 2048 && k <= 65535 * 512 &&
      k % (QK_K * mmq_few_nunits_stage(type, groups, tiles)) == 0);
  const int64_t units = k / QK_K;
  auto n = SymbolicSize{"rows"};
  TensorMatcher({n, units * bytes}).with_dtype<uint8_t>().with_device(device).verify(weight);
  // Only the buffer ends must align. Individual rows may start inside a 16-byte chunk.
  CHECK_HOST(reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0);
  const auto width = n.unwrap();
  CHECK_HOST(width > 0 && width <= INT32_MAX - rows && weight.numel() % 16 == 0);
  TensorMatcher({m, width}).with_dtype<T>().with_device(device).verify(out);
  TensorMatcher({units * groups * MMQ_FEW_Q8_1_INT4 * 4})
      .with_dtype<int32_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(scratch);
  const auto stream = LaunchKernel::resolve_device(device.unwrap());
  // Q8_0 needs 68 KiB for two stages of two 256-value units per warp.
  if constexpr (shared > 48 * 1024) {
    init_once(device.unwrap().device_id, [=] {
      CHECK_CUDA(cudaFuncSetAttribute(
          mul_mat_q_few<T, type, groups, tiles>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared));
    });
  }
  auto* q = static_cast<int4*>(scratch.data_ptr());
  LaunchKernel(dim3(groups * 8, (k + 511) / 512), 128, stream)(
      quantize_mmq_few_q8_1<T, mmq_few_ds_layout(type)>,
      static_cast<const T*>(x.data_ptr()),
      q,
      static_cast<int>(k),
      static_cast<int>(m));
  LaunchKernel((width + rows - 1) / rows, dim3(32, MMQ_FEW_NWARPS), stream, shared)(
      mul_mat_q_few<T, type, groups, tiles>,
      static_cast<const char*>(weight.data_ptr()),
      static_cast<const int4*>(q),
      static_cast<T*>(out.data_ptr()),
      static_cast<int>(units),
      static_cast<int>(width),
      static_cast<int>(m),
      units * bytes);
}
}  // namespace sglang
