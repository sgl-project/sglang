// Copyright (C) Marlin.2024 Elias Frantar
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
// distributed under the License is distributed on an "AS IS" BASIS,
// See the License for the specific language governing permissions and
// limitations under the License.

/*
 * Adapted from https://github.com/IST-DASLab/marlin
 */

#include <sgl_kernel/scalar_type.hpp>

#include "../gemm/marlin_moe/marlin_template.h"
#include <type_traits>

#define SGL_MARLIN_SCALE_PAIR(FIRST, SECOND) \
  "prmt.b32 %0, %2, 0, " #FIRST              \
  ";\n"                                      \
  "prmt.b32 %1, %2, 0, " #SECOND             \
  ";\n"                                      \
  "shl.b32 %0, %0, 4;\n"                     \
  "shl.b32 %1, %1, 4;\n"                     \
  "and.b32 %0, %0, 0x47f047f0;\n"            \
  "and.b32 %1, %1, 0x47f047f0;\n"

#define SGL_MARLIN_PARAMS                                                                                             \
  const int4 *a, const int4 *b, int4 *c, int4 *tmp, const int4 *s, const uint16_t *s2, int *locks, const int *sorted, \
      const int *ids, const int *counts
#define SGL_MARLIN_ARGS a, b, c, tmp, s, s2, locks, sorted, ids, counts
#define SGL_MARLIN_SKIP_ROW()                                                                 \
  if constexpr (compute_m8) {                                                                 \
    if (LOCAL16 ? (k % 2 * 8 + 2 * (threadIdx.x % 4) >= valid_rows) : (k % 2 != 0)) continue; \
  } else {                                                                                    \
    if (k / 8 * 16 + (threadIdx.x % 32) / 4 >= valid_rows) continue;                          \
  }

#define SGL_MARLIN_DECODE_SCALE(B0, B1)              \
  decode_nvfp4_pair(frag_b_quant[k2][0][j], B0, B1); \
  scale<scalar_t>(B0, frag_s[k2][j], 0);             \
  scale<scalar_t>(B1, frag_s[k2][j], 1)
#define SGL_MARLIN_MMA(A, B0, B1, C)      \
  if constexpr (compute_m8) {             \
    mma_trans<scalar_t>(A, B0, B1, C[0]); \
  } else {                                \
    mma<scalar_t>(A, B0, C[0]);           \
    mma<scalar_t>(A, B1, C[1]);           \
  }

namespace sglang {
using tvm::ffi::TensorView;
using TV = TensorView;

namespace device::decode_marlin {
using namespace device::marlin;

using namespace device::marlin_moe;

template <class Frag>
SGL_DEVICE void decode_nvfp4_pair(int q, Frag& even, Frag& odd) {
  int lo_even, hi_even, lo_odd, hi_odd;
  asm("{ .reg .b32 shifted;\nshl.b32 shifted, %4, 4;\nprmt.b32 %0, shifted, 0, 0xa280;\nprmt.b32 %1, %4, 0, "
      "0xa280;\nprmt.b32 %2, shifted, 0, 0xb391;\n"
      "prmt.b32 %3, %4, 0, 0xb391;\nshl.b32 %0, %0, 2;\nshl.b32 %1, %1, 2;\nshl.b32 %2, %2, 2;\nshl.b32 %3, %3, "
      "2;\nand.b32 %0, %0, 0x81c081c0;\n"
      "and.b32 %1, %1, 0x81c081c0;\nand.b32 %2, %2, 0x81c081c0;\nand.b32 %3, %3, 0x81c081c0; }\n"
      : "=&r"(lo_even), "=&r"(hi_even), "=&r"(lo_odd), "=&r"(hi_odd)
      : "r"(q));
  ((int*)(&even))[0] = lo_even;
  ((int*)(&even))[1] = hi_even;
  ((int*)(&odd))[0] = lo_odd;
  ((int*)(&odd))[1] = hi_odd;
}

template <
    int threads,
    int RouteM,
    int ThreadM,
    int ThreadN,
    int ThreadK,
    bool m8,
    int stages,
    bool COMPUTE8 = 0,
    bool WAIT_INPUT = 0,
    bool LOCAL16 = 0>
SGL_DEVICE void MarlinBody(
    const int4* __restrict__ A,
    const int4* __restrict__ B,
    int4* __restrict__ C,
    int4* __restrict__ C_tmp,
    const int4* __restrict__ scales_ptr,
    const uint16_t* __restrict__ scale2_ptr,
    const int* __restrict__ sorted_routes,
    const int* __restrict__ expert_ids_ptr,
    const int* __restrict__ padded_counts,
    int top_k,
    int prob_n,
    int prob_k,
    int* locks) {
  using scalar_t = bf16_t;
  using Dtype = ScalarType<scalar_t>;
  using scalar_t2 = typename Dtype::scalar_t2;
  using FragA = typename Dtype::FragA;
  using FragB = typename Dtype::FragB;
  using FragC = typename Dtype::FragC;
  using FragS = typename Dtype::FragS;
#define SGL_TX threadIdx.x
  extern __shared__ int4 sh[];
  scalar_t2 global_scale;

  const int pack_factor = 8;
  static_assert(ThreadM == 1 || !m8);
  const int moe_block_size = m8 ? 8 : (16 * RouteM);
  const bool projected = RouteM > 1 && ThreadM == 1, compute_m8 = m8 || COMPUTE8;
  const int compute_m = LOCAL16 ? 16 : (compute_m8 ? 8 : 16 * ThreadM);
  static_assert(!LOCAL16 || (compute_m8 && RouteM == 1 && ThreadM == 1));
  const int scales_expert_stride = prob_n * prob_k / 256, padded_rows = padded_counts[0];
  if constexpr (RouteM > 1 && ThreadM > 1) {
    if ((padded_counts[1] & 65535) <= 16) return;
  }
  bool dense_call = (padded_counts[1] & 65536) != 0;
  if constexpr (projected) {
    if (dense_call) return;
  }
  bool single_column = RouteM > 1 && (ThreadM == 1 || !dense_call);
  if (!single_column && blockIdx.y > 0) return;
  int parallel = padded_rows / moe_block_size;
  if (parallel == 0) return;
  int k_tiles = prob_k / 16 / ThreadK, n_tiles = prob_n / 16 / ThreadN,
      iters = div_ceil(k_tiles * n_tiles * parallel, gridDim.x);

  int start_idx = iters * blockIdx.x, slice_part = start_idx / k_tiles + (single_column ? blockIdx.y : 0);
  int segment_start = max(start_idx, slice_part * k_tiles);
  if (segment_start >= iters * (blockIdx.x + 1) || slice_part >= n_tiles * parallel) return;
  int slice_row = segment_start - slice_part * k_tiles, slice_col = slice_part, slice_iters, slice_count = 0, slice_idx;

  int par_id = 0, block_id = -1, expert_id = 0, old_expert_id = 0, B_expert_off = 0;

  int4* sh_new = sh + 2 * moe_block_size;

  int valid_rows = 0, locks_off = 0;

  if (slice_part >= n_tiles) {
    slice_col = slice_part % n_tiles;
    par_id = slice_part / n_tiles;
  }
  if (parallel * n_tiles >= gridDim.x) {
    locks_off = blockIdx.x;
  } else {
    locks_off = (iters * blockIdx.x) / k_tiles - 1;
  }
  constexpr int cached_rows = div_ceil((16 * ThreadM) * (16 * ThreadK / 8), threads);
  int a_row_offsets[cached_rows];
  auto read_moe_block_data = [&](int block_id) {
    valid_rows = padded_counts[2 + block_id];
#pragma unroll
    for (int i = 0; i < cached_rows; i++) {
      const int width = 16 * ThreadK / 8;
      int row = threads / width * i + SGL_TX / width,
          id = row < valid_rows ? __ldg(sorted_routes + block_id * moe_block_size + row) : 0;
      a_row_offsets[i] = int(id / top_k) * (prob_k / 8);
    }
  };

  auto update_next_moe_block_data = [&]() {
    if (par_id >= parallel) return;

    old_expert_id = expert_id;

    block_id = par_id;
    expert_id = expert_ids_ptr[block_id];

    uint16_t val = scale2_ptr[expert_id];
    global_scale = Dtype::num2num2(*reinterpret_cast<scalar_t*>(&val));

    B_expert_off = expert_id * prob_n * prob_k / (pack_factor * 4);
    scales_ptr += (expert_id - old_expert_id) * scales_expert_stride;

    read_moe_block_data(block_id);
  };

  auto init_slice = [&]() {
    slice_iters = iters * (blockIdx.x + 1) - (k_tiles * slice_part + slice_row);
    if (slice_iters < 0 || slice_part >= n_tiles * parallel) slice_iters = 0;
    if (slice_iters == 0) return;
    if (slice_row + slice_iters > k_tiles) slice_iters = k_tiles - slice_row;
    slice_count = 1;
    slice_idx = 0;
    int col_first = iters * div_ceil(k_tiles * slice_part, iters);
    if (col_first <= k_tiles * (slice_part + 1)) {
      int col_off = col_first - k_tiles * slice_part;
      slice_count = div_ceil(k_tiles - col_off, iters);
      if (col_off > 0) slice_count++;
      int delta_first = iters * blockIdx.x - col_first;
      if (delta_first < 0 || (col_off == 0 && delta_first == 0))
        slice_idx = slice_count - 1;
      else {
        slice_idx = slice_count - 1 - delta_first / iters;
        if (col_off > 0) slice_idx--;
      }
    }
    locks_off = (k_tiles * slice_part) / iters;

    if (slice_col == n_tiles) {
      slice_col = 0;
      par_id++;
      update_next_moe_block_data();
    }
  };

  if constexpr (RouteM > 1) {
    int valid = padded_counts[2 + par_id];
    if constexpr (ThreadM == 1) {
      if (valid > 16) return;
    } else {
      if (!dense_call && valid <= 16) return;
    }
  }
  update_next_moe_block_data();
  init_slice();

  int a_gl_stride = prob_k / 8;
  const int a_sh_stride = 16 * ThreadK / 8, a_gl_rd_delta_o = 16 * ThreadK / 8;
  int a_gl_rd_delta_i = a_gl_stride * (threads / a_gl_rd_delta_o);
  const int a_sh_wr_delta = a_sh_stride * (threads / a_gl_rd_delta_o),
            a_sh_rd_delta_o = 2 * ((threads / 32) / (ThreadN / 4));
  constexpr int a_sh_rd_delta_i = a_sh_stride * 16, a_sh_stage = a_sh_stride * (16 * ThreadM),
                a_sh_wr_iters = div_ceil(a_sh_stage, a_sh_wr_delta);

  int b_gl_stride = 16 * prob_n / (pack_factor * 4);
  const int b_sh_stride = ((ThreadN * 16) * 16 / pack_factor) / 4, b_thread_vecs = 1,
            b_sh_stride_threads = b_sh_stride / b_thread_vecs;

  int b_gl_rd_delta_o = b_gl_stride * ThreadK, b_gl_rd_delta_i = b_gl_stride * (threads / b_sh_stride_threads);
  const int b_sh_wr_delta = threads * b_thread_vecs, b_sh_rd_delta = threads * b_thread_vecs,
            b_sh_stage = b_sh_stride * ThreadK;
  const int b_sh_wr_iters = b_sh_stage / b_sh_wr_delta;

  int s_gl_stride = prob_n / 16;
  const int s_sh_stride = ThreadN, s_tb_groups = ThreadK, s_sh_stage = s_tb_groups * s_sh_stride;
  int s_gl_rd_delta = s_gl_stride;
  const int tb_k = 16 * ThreadK;

  int a_gl_rd_row = SGL_TX / a_gl_rd_delta_o, a_gl_rd_col = a_gl_rd_delta_o * slice_row + SGL_TX % a_gl_rd_delta_o;

  int a_sh_wr = a_sh_stride * (SGL_TX / a_gl_rd_delta_o) + (SGL_TX % a_gl_rd_delta_o);
  int a_sh_rd =
      a_sh_stride * ((SGL_TX % 32) % (16 / (compute_m8 ? 2 : 1))) + (SGL_TX % 32) / (16 / (compute_m8 ? 2 : 1));
  if constexpr (LOCAL16) {
    int lane = SGL_TX % 32;
    a_sh_rd = a_sh_stride * (lane % 8 + 8 * (lane / 16)) + (lane / 8) % 2;
  }
  a_sh_rd += 2 * ((SGL_TX / 32) / (ThreadN / 4));

  int b_gl_rd = b_gl_stride * (SGL_TX / b_sh_stride_threads) + (SGL_TX % b_sh_stride_threads) * b_thread_vecs;
  b_gl_rd += b_sh_stride * slice_col;
  b_gl_rd += b_gl_rd_delta_o * slice_row;
  auto b_sh_wr = SGL_TX * b_thread_vecs;
  auto b_sh_rd = SGL_TX * b_thread_vecs;

  const int k_iter_size = tb_k / b_sh_wr_iters;

  int s_gl_rd;

  s_gl_rd =
      s_gl_stride * ((ThreadK * slice_row) + SGL_TX / s_sh_stride) + s_sh_stride * slice_col + SGL_TX % s_sh_stride;

  auto s_sh_wr = SGL_TX;
  bool s_sh_wr_pred = SGL_TX < s_sh_stage;

  int s_sh_rd;
  s_sh_rd = 8 * ((SGL_TX / 32) % (ThreadN / 4)) + (SGL_TX % 32) / 4;

  auto transform_a = [&](int i) {
    int row = i / a_gl_rd_delta_o;
    return a_gl_rd_delta_o * row + (i % a_gl_rd_delta_o) ^ (row % 8);
  };
  int a_sh_wr_trans[a_sh_wr_iters];
#pragma unroll
  for (int i = 0; i < a_sh_wr_iters; i++)
    a_sh_wr_trans[i] = transform_a(a_sh_wr_delta * i + a_sh_wr);
  int a_sh_rd_trans[b_sh_wr_iters][ThreadM];
#pragma unroll
  for (int i = 0; i < b_sh_wr_iters; i++) {
#pragma unroll
    for (int j = 0; j < ThreadM; j++)
      a_sh_rd_trans[i][j] = transform_a(a_sh_rd_delta_o * i + a_sh_rd_delta_i * j + a_sh_rd);
  }

  const int4* B_ptr[b_sh_wr_iters];
#pragma unroll
  for (int i = 0; i < b_sh_wr_iters; i++)
    B_ptr[i] = B + B_expert_off + b_gl_rd_delta_i * i + b_gl_rd;

  const int sh_red_size = (2 * ThreadN + 1) * 16 * ThreadM, sh_b_size = stages * b_sh_stage;
  static_assert(!LOCAL16 || sh_b_size >= 4 * threads);
  int4 *sh_b = sh_new, *sh_red = sh_new;

  const int sh_size_b_red_min = (sh_red_size < sh_b_size ? sh_red_size : sh_b_size),
            sh_size_b_red_max = (sh_red_size > sh_b_size ? sh_red_size : sh_b_size);
  const int sh_bias_size = (ThreadN * 16 / 8);
  const int sh_b_red_bias_size =
      sh_size_b_red_max > (sh_size_b_red_min + sh_bias_size) ? sh_size_b_red_max : (sh_size_b_red_min + sh_bias_size);
  const int sh_s_size = stages * s_sh_stage;
  int4* sh_s = sh_new + sh_b_red_bias_size;
  const bool expand_scales = threads == 128 && ThreadM == 1;
  int4 *sh_se = sh_s + sh_s_size, *sh_a = sh_s + sh_s_size * (expand_scales ? 3 : 1);

  FragA frag_a[2][LOCAL16 ? 2 : ThreadM];
  I4 frag_b_quant[2][b_thread_vecs];
  FragC frag_c[ThreadM][4][2];
  FragS frag_s[2][4];

  auto zero_accums = [&]() {
#pragma unroll
    for (int i = 0; i < ThreadM * 4 * 2 * 4; i++)
      ((float*)(frag_c))[i] = 0;
  };

  const int max_num_stage_groups = 1;
  int raw_scale_index;
  uint64_t weight_policy;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(weight_policy));
  const int4* A_ptr[a_sh_wr_iters];
  bool primary_waited = 0, defer_input = false;
  auto fetch_input_stage = [&](int pipe_a) {
    int4* sh_a_stage = sh_a + compute_m * a_sh_stride * pipe_a;
#pragma unroll
    for (int i = 0; i < a_sh_wr_iters; i++) {
      int row = a_gl_rd_delta_i / a_gl_stride * i + a_gl_rd_row;
      cp_async4_pred(&sh_a_stage[a_sh_wr_trans[i]], A_ptr[i], row < valid_rows);
      A_ptr[i] += a_gl_rd_delta_o;
    }
  };
  auto fetch_to_shared = [&](int pipe, int a_off, bool pred = 1, int pipe_a = 0) {
    if (pred) {
      if constexpr (RouteM > 1) {
        if (!defer_input) fetch_input_stage(pipe_a);
      }

      int4* sh_b_stage = sh_b + b_sh_stage * pipe;
#pragma unroll
      for (int i = 0; i < b_sh_wr_iters; i++) {
#pragma unroll
        for (int j = 0; j < b_thread_vecs; j++) {
          uint32_t dst = __cvta_generic_to_shared(&sh_b_stage[b_sh_wr_delta * i + b_sh_wr + j]);
          asm volatile(
              "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(dst),
              "l"(B_ptr[i] + j),
              "l"(weight_policy));
        }

        B_ptr[i] += b_gl_rd_delta_o;
      }

      if constexpr (expand_scales) {
        unsigned dst = __cvta_generic_to_shared(((int*)(sh_s + s_sh_stage * pipe)) + SGL_TX);
        const int* src = ((const int*)(scales_ptr)) + raw_scale_index;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dst), "l"(src));
        raw_scale_index += s_gl_stride * s_tb_groups * 4;
      } else {
        int4* sh_s_stage = sh_s + s_sh_stage * pipe;
        if (pipe % div_ceil(1, ThreadK) == 0) {
          if (s_sh_wr_pred) {
            cp_async4(&sh_s_stage[s_sh_wr], &scales_ptr[s_gl_rd]);
          }
          s_gl_rd += s_gl_rd_delta * s_tb_groups;
        }
      }

      if constexpr (RouteM == 1) {
        fetch_input_stage(pipe_a);
      }
    }
    cp_async_fence();
  };

  auto wait_for_stage = [&](int ready_pipe) {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(stages - 2) : "memory");
    if constexpr (expand_scales) {
      int q = ((int*)(sh_s + s_sh_stage * ready_pipe))[SGL_TX];
      int2 out;
      asm(SGL_MARLIN_SCALE_PAIR(0xa280, 0xb391) : "=&r"(out.x), "=&r"(out.y) : "r"(q));
      ((int2*)(sh_se + s_sh_stage * 2 * ready_pipe))[SGL_TX] = out;
    }
    __syncthreads();
  };

  auto fetch_to_registers = [&](int k, int pipe, int pipe_a = 0) {
    int4* sh_a_stage = sh_a + compute_m * a_sh_stride * pipe_a;
    if constexpr (LOCAL16) {
      unsigned addr = __cvta_generic_to_shared(&sh_a_stage[a_sh_rd_trans[k % b_sh_wr_iters][0]]);
      int *a0 = ((int*)(&frag_a[k % 2][0])), *a1 = ((int*)(&frag_a[k % 2][1]));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                   : "=r"(a0[0]), "=r"(a0[1]), "=r"(a1[0]), "=r"(a1[1])
                   : "r"(addr));
    } else {
#pragma unroll
      for (int i = 0; i < ThreadM; i++) {
        if (i < 2 || i * 16 < valid_rows)
          ldsm<compute_m8 ? 2 : 4, scalar_t>(frag_a[k % 2][i], &sh_a_stage[a_sh_rd_trans[k % b_sh_wr_iters][i]]);
      }
    }
    int4* sh_b_stage = sh_b + b_sh_stage * pipe;

#pragma unroll
    for (int i = 0; i < b_thread_vecs; i++) {
      frag_b_quant[k % 2][i] = *reinterpret_cast<I4*>(&sh_b_stage[b_sh_rd_delta * (k % b_sh_wr_iters) + b_sh_rd + i]);
    }
  };

  auto fetch_scales_to_registers = [&](int k, int full_pipe) {
    int pipe = full_pipe % stages;

    auto warp_id = SGL_TX / 32;
    int n_warps = ThreadN / 4;

    int warp_row = warp_id / n_warps, cur_k = warp_row * 16;
    cur_k += k_iter_size * (k % b_sh_wr_iters);
    int k_blocks = cur_k / 16, cur_group_id = k_blocks;

    int4* sh_s_stage = sh_s + s_sh_stage * pipe;

    if constexpr (expand_scales)
      ((int4*)(&frag_s[k % 2]))[0] = sh_se[s_sh_stage * 2 * pipe + s_sh_rd + cur_group_id * (2 * s_sh_stride)];
    else {
      ((int2*)(&frag_s[k % 2]))[0] = ((int2*)(sh_s_stage))[s_sh_rd + cur_group_id * (2 * s_sh_stride)];
    }

    return;
  };

  FragB look0[2][1], look1[2][1];
  auto decode_lookahead = [&](int k) {
    if constexpr (threads == 128 && RouteM == 1 && ThreadM == 1 && !m8) {
      int k2 = k % 2;
#pragma unroll
      for (int r = 0; r < 1; r++) {
        int j = r;
        FragB* b0 = look0[k2];
        FragB* b1 = look1[k2];
        SGL_MARLIN_DECODE_SCALE(b0[r], b1[r]);
      }
    }
  };
  auto matmul = [&](int k) {
    int k2 = k % 2;

    if constexpr (!expand_scales) {
      int s_quant_0 = ((int*)(frag_s[k2]))[0], s_quant_1 = ((int*)(frag_s[k2]))[1];

      auto convert_scale = [](int q, scalar_t2* dst) {
        int odd, even;
        asm(SGL_MARLIN_SCALE_PAIR(0xb391, 0xa280) : "=&r"(odd), "=&r"(even) : "r"(q));
        ((int*)(dst))[0] = even;
        ((int*)(dst))[1] = odd;
      };
      convert_scale(s_quant_0, reinterpret_cast<scalar_t2*>(&frag_s[k2]));
      convert_scale(s_quant_1, reinterpret_cast<scalar_t2*>(&frag_s[k2]) + 2);
    }

    if constexpr (ThreadM == 1) {
#pragma unroll
      for (int first = 0; first < 4; first += 4) {
        FragB b0[4], b1[4];
#pragma unroll
        for (int r = 0; r < 4; r++) {
          int j = first + r;
          if (threads == 128 && RouteM == 1 && !m8 && r < 1) {
            b0[r] = look0[k2][r];
            b1[r] = look1[k2][r];
          } else {
            SGL_MARLIN_DECODE_SCALE(b0[r], b1[r]);
          }
        }
        if constexpr (LOCAL16) {
#pragma unroll
          for (int r = 0; r < 4; ++r)
            mma_trans<scalar_t>(frag_a[k2][0], b0[r], b1[r], frag_c[0][first + r][0]);
          if (valid_rows > 8) {
#pragma unroll
            for (int r = 0; r < 4; ++r)
              mma_trans<scalar_t>(frag_a[k2][1], b0[r], b1[r], frag_c[0][first + r][1]);
          }
        } else {
#pragma unroll
          for (int r = 0; r < 4; r++) {
            int j = first + r;
            SGL_MARLIN_MMA(frag_a[k2][0], b0[r], b1[r], frag_c[0][j])
          }
        }
      }
    } else {
#pragma unroll
      for (int jb = 0; jb < 4; jb += 2) {
        FragB decoded0[2], decoded1[2];
#pragma unroll
        for (int jj = 0; jj < 2; jj++) {
          int j = jb + jj;
          FragB& frag_b0 = decoded0[jj];
          FragB& frag_b1 = decoded1[jj];
          SGL_MARLIN_DECODE_SCALE(frag_b0, frag_b1);
        }
#pragma unroll
        for (int jj = 0; jj < 2; jj++) {
          int j = jb + jj;
          FragB& frag_b0 = decoded0[jj];
          FragB& frag_b1 = decoded1[jj];
#pragma unroll
          for (int i = 0; i < ThreadM; i++) {
            if (i >= 2 && i * 16 >= valid_rows) continue;
            SGL_MARLIN_MMA(frag_a[k2][i], frag_b0, frag_b1, frag_c[i][j])
          }
        }
      }
    }
  };

  auto thread_block_reduce = [&]() {
    const int red_off = threads / b_sh_stride_threads / 2;
    if (red_off >= 1) {
      auto red_idx = SGL_TX / b_sh_stride_threads;
      const int red_sh_stride = b_sh_stride_threads * 4 * 2, red_sh_delta = b_sh_stride_threads;
      int red_sh_rd = red_sh_stride * (SGL_TX / b_sh_stride_threads) + (SGL_TX % b_sh_stride_threads);

#pragma unroll
      for (int m_block = 0; m_block < ThreadM; m_block++) {
        if (m_block >= 2 && m_block * 16 >= valid_rows) continue;
#pragma unroll
        for (int i = red_off; i > 0; i /= 2) {
          if (i <= red_idx && red_idx < 2 * i) {
#pragma unroll
            for (int j = 0; j < 4 * 2; j += (compute_m8 && !LOCAL16 ? 2 : 1)) {
              if (LOCAL16 && j % 2 && valid_rows <= 8) continue;
              int red_sh_wr = red_sh_delta * j + (red_sh_rd - red_sh_stride * i);
              if (i < red_off) {
                float *c_rd = ((float*)(&sh_red[red_sh_delta * j + red_sh_rd])), *c_wr = ((float*)(&sh_red[red_sh_wr]));
#pragma unroll
                for (int k = 0; k < 4; k++)
                  reinterpret_cast<FragC*>(frag_c)[4 * 2 * m_block + j][k] += c_rd[k] + c_wr[k];
              }
              sh_red[red_sh_wr] = ((int4*)(&frag_c))[4 * 2 * m_block + j];
            }
          }
          __syncthreads();
        }
        if (red_idx == 0) {
#pragma unroll
          for (int i = 0; i < 4 * 2; i += (compute_m8 && !LOCAL16 ? 2 : 1)) {
            if (LOCAL16 && i % 2 && valid_rows <= 8) continue;
            float* c_rd = ((float*)(&sh_red[red_sh_delta * i + red_sh_rd]));
#pragma unroll
            for (int j = 0; j < 4; j++)
              reinterpret_cast<FragC*>(frag_c)[4 * 2 * m_block + i][j] += c_rd[j];
          }
        }
        __syncthreads();
      }
    }
  };

  auto global_reduce_fp32 = [&](bool first = 0, bool last = 0) {
    const int tb_m = ThreadM * 16, tb_n = ThreadN * 16, c_size = tb_m * tb_n * sizeof(float) / 16,
              active_threads = 32 * ThreadN / 4;
    bool is_th_active = SGL_TX < active_threads;

    const int num_floats = ThreadM * 4 * 2 * 4, th_size = num_floats * sizeof(float) / 16;

    int c_cur_offset = locks_off * c_size;

    if (!is_th_active) {
      return;
    }

    if (!first) {
      float* frag_c_ptr = ((float*)(&frag_c));
#pragma unroll
      for (int k = 0; k < th_size; k++) {
        SGL_MARLIN_SKIP_ROW()

        int4 raw = C_tmp[c_cur_offset + active_threads * k + SGL_TX];
        float* sh_c_ptr = ((float*)(&raw));
#pragma unroll
        for (int f = 0; f < 4; f++) {
          frag_c_ptr[k * 4 + f] += sh_c_ptr[f];
        }
      }
    }

    if (!last) {
      int4* frag_c_ptr = ((int4*)(&frag_c));
#pragma unroll
      for (int k = 0; k < th_size; k++) {
        SGL_MARLIN_SKIP_ROW()

        C_tmp[c_cur_offset + active_threads * k + SGL_TX] = frag_c_ptr[k];
      }
    }
  };

  auto write_result = [&](bool last) {
    int c_gl_stride = prob_n / 8;
    const int c_sh_stride = 2 * ThreadN + 1;
    int c_gl_wr_delta = c_gl_stride * (threads / (2 * ThreadN));
    const int c_sh_rd_delta = c_sh_stride * (threads / (2 * ThreadN));

    int c_gl_wr = c_gl_stride * (SGL_TX / (2 * ThreadN)) + (SGL_TX % (2 * ThreadN));
    c_gl_wr += (2 * ThreadN) * slice_col;
    int c_sh_wr;
    if constexpr (compute_m8) {
      c_sh_wr = (8 * c_sh_stride) * ((SGL_TX % 32) % 4 * 2) + (SGL_TX % 32) / 4;
      c_sh_wr += 64 * (SGL_TX / 32);
    } else {
      c_sh_wr = (4 * c_sh_stride) * ((SGL_TX % 32) / 4) + (SGL_TX % 32) % 4;
      c_sh_wr += 32 * (SGL_TX / 32);
    }

    int c_sh_rd = c_sh_stride * (SGL_TX / (2 * ThreadN)) + (SGL_TX % (2 * ThreadN));

    auto write = [&](int idx, float c0, float c1) {
      scalar_t2 res = Dtype::nums2num2(Dtype::float2num(c0), Dtype::float2num(c1));

      if constexpr (true) {
        res = __hmul2(res, global_scale);
      }

      if constexpr (compute_m8) {
        ((scalar_t*)sh_red)[idx] = res.x;
        ((scalar_t*)sh_red)[idx + 8 * c_sh_stride] = res.y;
      } else {
        ((scalar_t2*)sh_red)[idx] = res;
      }
    };

    if (SGL_TX / 32 < ThreadN / 4) {
#pragma unroll
      for (int i = 0; i < (LOCAL16 ? 2 : ThreadM); i++) {
        if (LOCAL16 ? (i == 1 && valid_rows <= 8) : (i >= 2 && i * 16 >= valid_rows)) continue;
#pragma unroll
        for (int j = 0; j < 4; j++) {
          if constexpr (compute_m8) {
            int wr = c_sh_wr + 16 * j;
            FragC& v = frag_c[LOCAL16 ? 0 : i][j][LOCAL16 ? i : 0];
            write(wr, v[0], v[1]);
            write(wr + 8, v[2], v[3]);
          } else {
            int wr = c_sh_wr + 8 * j;
            write(wr + (4 * c_sh_stride) * 0 + 0, frag_c[i][j][0][0], frag_c[i][j][0][1]);
            write(wr + (4 * c_sh_stride) * 8 + 0, frag_c[i][j][0][2], frag_c[i][j][0][3]);
            write(wr + (4 * c_sh_stride) * 0 + 4, frag_c[i][j][1][0], frag_c[i][j][1][1]);
            write(wr + (4 * c_sh_stride) * 8 + 4, frag_c[i][j][1][2], frag_c[i][j][1][3]);
          }
        }
        c_sh_wr += 16 * (4 * c_sh_stride);
      }
    }
    __syncthreads();

#pragma unroll
    for (int i = 0; i < div_ceil(16 * ThreadM, threads / (2 * ThreadN)); i++) {
      int row = c_gl_wr / c_gl_stride;
      if (row < valid_rows) {
        int sorted_row = __ldg(sorted_routes + block_id * moe_block_size + row),
            true_idx = sorted_row * c_gl_stride + c_gl_wr % c_gl_stride;

        {
          C[true_idx] = sh_red[c_sh_rd];
        }
        c_gl_wr += c_gl_wr_delta;
        c_sh_rd += c_sh_rd_delta;
      }
    }
    __syncthreads();
  };

  auto start_pipes = [&]() {
    defer_input = WAIT_INPUT && !primary_waited;
#pragma unroll
    for (int i = 0; i < a_sh_wr_iters; i++)
      A_ptr[i] = A + a_row_offsets[i] + a_gl_rd_col;
    raw_scale_index = (s_gl_stride * (ThreadK * slice_row + SGL_TX / (s_sh_stride * 4)) + s_sh_stride * slice_col) * 4 +
                      SGL_TX % (s_sh_stride * 4);

#pragma unroll
    for (int i = 0; i < stages - 1; i++) {
      fetch_to_shared(i, i, i < slice_iters, i);
    }

    if constexpr (WAIT_INPUT) {
      if (defer_input) {
        sglang::device::PDLWaitPrimary<true>();
#pragma unroll
        for (int i = 0; i < stages - 1; i++)
          if (i < slice_iters) fetch_input_stage(i);
        cp_async_fence();
        cp_async_wait<0>();
        __syncthreads();
        primary_waited = true;
        defer_input = false;
      }
    }
    zero_accums();
    wait_for_stage(0);

    fetch_to_registers(0, 0);
    fetch_scales_to_registers(0, 0);

    decode_lookahead(0);
    a_gl_rd_col += a_gl_rd_delta_o * (stages - 1);
  };
  while (slice_iters) {
    bool skip = RouteM > 1 && ThreadM > 1 && !dense_call && valid_rows <= 16;
    if (!skip) {
      start_pipes();
      do {
        for (int stage_group = 0; stage_group < max_num_stage_groups; stage_group++) {
#pragma unroll
          for (int pipe = 0; pipe < stages;) {
#pragma unroll
            for (int k = 0; k < b_sh_wr_iters; k++) {
              int idx = (pipe >= stages && stage_group == max_num_stage_groups - 1) ? (pipe - stages)
                                                                                    : (pipe + stage_group * stages);
              fetch_to_registers(k + 1, pipe % stages, idx);
              fetch_scales_to_registers(k + 1, pipe);

              decode_lookahead(k + 1);
              if (k == b_sh_wr_iters - 2) {
                int idx = (pipe >= 1 && stage_group == max_num_stage_groups - 1)
                              ? (pipe - 1)
                              : (pipe + (stage_group + 1) * stages - 1);
                fetch_to_shared((pipe + stages - 1) % stages, pipe, slice_iters >= stages, idx);
                pipe++;
                wait_for_stage(pipe % stages);
              }
              matmul(k);
            }
            slice_iters--;
            if (slice_iters == 0) {
              break;
            }
          }

          a_gl_rd_col += a_gl_rd_delta_o * stages;

          if (slice_iters == 0) {
            break;
          }
        }
      } while (slice_iters);
      cp_async_wait<0>();
      bool last = slice_idx == slice_count - 1;

      thread_block_reduce();

      if (slice_count > 1) {
        if (slice_idx) barrier_acquire(&locks[locks_off], slice_idx);
        global_reduce_fp32(slice_idx == 0, last);
        if (!last) {
          __syncthreads();
          if (SGL_TX == 0) {
            int next = slice_idx + 1;
            asm volatile("st.global.release.gpu.b32 [%0], %1;" ::"l"(&locks[locks_off]), "r"(next) : "memory");
          }
        } else if (SGL_TX == 0)
          locks[locks_off] = 0;
      }

      if (last) {
        write_result(last);
      }
    }
    if (single_column) return;
    slice_row = 0;
    slice_part++;
    slice_col++;
    init_slice();

    if (slice_iters) {
      a_gl_rd_col = (SGL_TX % a_gl_rd_delta_o);
#pragma unroll
      for (int i = 0; i < b_sh_wr_iters; i++)
        B_ptr[i] = B + B_expert_off + b_gl_rd_delta_i * i + b_gl_stride * (SGL_TX / b_sh_stride_threads) +
                   (SGL_TX % b_sh_stride_threads) * b_thread_vecs + b_sh_stride * slice_col;

      s_gl_rd =
          s_gl_stride * ((ThreadK * slice_row) + SGL_TX / s_sh_stride) + s_sh_stride * slice_col + SGL_TX % s_sh_stride;
    }
  }
}
}  // namespace device::decode_marlin
}  // namespace sglang
#undef SGL_TX
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>
namespace sglang {
namespace device::decode_marlin {
// Compute the routed expert tile for this block.
template <int BM, int CM, int N, int K, int TK, int TN, int NT, int TOPK, bool WAIT_INPUT = 0>
__global__ void DecodeMarlin(SGL_MARLIN_PARAMS, int m, int smem) {
  if constexpr (BM <= 16) {
    sglang::device::PDLWaitPrimary<true>();
    sglang::device::PDLTriggerSecondary<true>();
  }
#ifdef SGLANG_MARLIN_LOCAL_SMALL_ROW
  if constexpr (BM == 16 && CM == 1) {
    if ((counts[1] & 65535) <= 8)
      MarlinBody<NT, 1, 1, TN / 16, TK / 16, false, TK == 128 ? 4 : 6, true>(
          a, b, c, tmp, s, s2, sorted, ids, counts, TOPK, N, K, locks);
    else
      MarlinBody<NT, 1, 1, TN / 16, TK / 16, false, TK == 128 ? 4 : 6, true, false, true>(
          a, b, c, tmp, s, s2, sorted, ids, counts, TOPK, N, K, locks);
    return;
  }
#endif
  if constexpr (CM == 1 && BM != 8) {
    int live = counts[1] & 65535;
    if constexpr (BM > 16) {
      int parallel = counts[0] / BM;
      if (parallel == 0 || (counts[1] & 65536)) return;
      int iters = ((K / TK) * (N / TN) * parallel + gridDim.x - 1) / gridDim.x,
          col = (iters * blockIdx.x) / (K / TK) + blockIdx.y, tile = col / (N / TN);
      if (tile >= parallel) return;
      live = counts[2 + tile];
    }
    if (live <= 8) {
      MarlinBody<
          NT,
          (BM + 15) / 16,
          CM,
          TN / 16,
          TK / 16,
          BM == 8,
          ((CM > 1) ? 4 : ((BM <= 16 && TK == 128) ? 4 : 6)),
          true,
          WAIT_INPUT>(a, b, c, tmp, s, s2, sorted, ids, counts, TOPK, N, K, locks);
      return;
    }
  }
  MarlinBody<
      NT,
      (BM + 15) / 16,
      CM,
      TN / 16,
      TK / 16,
      BM == 8,
      ((CM > 1) ? 4 : ((BM <= 16 && TK == 128) ? 4 : 6)),
      false,
      WAIT_INPUT>(a, b, c, tmp, s, s2, sorted, ids, counts, TOPK, N, K, locks);
}
template <int BM>
int decode_overlap_registers(int nt) {
  if constexpr (BM > 16) {
    cudaFuncAttributes attr;
    host::RuntimeCheck(nt == 128, "overlap requires the checked thread geometry");
    cudaFuncGetAttributes(&attr, DecodeMarlin<BM, (BM + 15) / 16, 4096, 4096, 64, 128, 128, 1, true>);

    return ((attr.numRegs + 31) / 32) * 32 * nt;
  }
  return 0;
}
}  // namespace device::decode_marlin
template <int BM, int CM, int N, int K, int TK, int TN, int NT, int TOPK, bool WAIT_INPUT = 0>
void launch_projected(SGL_MARLIN_PARAMS, int m, int blocks, cudaStream_t stream) {
  const int stages = (CM > 1) ? 4 : ((BM <= 16 && TK == 128) ? 4 : 6), bs = TN * TK / 32,
            red = (2 * (TN / 16) + 1) * 16 * CM;
  const int bmax = stages * bs > red ? stages * bs : red, bmin = stages * bs < red ? stages * bs : red,
            brb = bmax > bmin + TN / 8 ? bmax : bmin + TN / 8;
  const int scale = stages * (TK / 16) * (TN / 16) * ((NT == 128 && CM == 1) ? 3 : 1),
            ast = stages * (BM == 8 ? 8 : 16 * CM) * (TK / 8);
  const int smem = (2 * BM + brb + scale + ast) * 16 + 1024;
  auto kernel = device::decode_marlin::DecodeMarlin<BM, CM, N, K, TK, TN, NT, TOPK, WAIT_INPUT>;
  cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if constexpr (BM > 16) cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 75);
  int maxparallel = (m * TOPK + 32 * (BM - 1)) / BM, maxiters = (K / TK * (N / TN) * maxparallel + blocks - 1) / blocks;
  int segments = BM > 16 ? (maxiters + K / TK - 1) / (K / TK) + 1 : 1;
  if constexpr (BM <= 16 || WAIT_INPUT) {
    host::LaunchKernel(dim3(blocks, segments), dim3(NT), stream, smem)
        .enable_pdl(true)(kernel, SGL_MARLIN_ARGS, m, smem);
  } else {
    kernel<<<dim3(blocks, segments), NT, smem, stream>>>(SGL_MARLIN_ARGS, m, smem);
  }
}
template <int BM, int N, int K, int TOPK>
void launch_decode_marlin(
    SGL_MARLIN_PARAMS, int m, int tk, int tn, int nt, int blocks, int smem, cudaStream_t stream, int mode) {
  bool overlap = (mode & 4) != 0;
  mode &= 3;
  if (mode == 2) {
    tmp += blocks * 16 * tn / 4;
    locks += blocks;
  }
  if constexpr (BM > 16 && TOPK == 1) {
    if (overlap) {
      host::RuntimeCheck(tn == 128 && nt == 128 && mode == 2, "invalid overlap geometry or projection");
      launch_projected<BM, (BM + 15) / 16, N, K, 64, 128, 128, TOPK, true>(SGL_MARLIN_ARGS, m, blocks, stream);
      return;
    }
  }
  if (tn == 128 && nt == 128) {
    if (mode != 2) launch_projected<BM, 1, N, K, 64, 128, 128, TOPK>(SGL_MARLIN_ARGS, m, blocks, stream);
    if constexpr (BM > 16)
      if (mode != 1) launch_projected<BM, (BM + 15) / 16, N, K, 64, 128, 128, TOPK>(SGL_MARLIN_ARGS, m, blocks, stream);
  } else if constexpr (BM <= 16) {
    if (mode != 2) launch_projected<BM, 1, N, K, 128, 128, 256, TOPK>(SGL_MARLIN_ARGS, m, blocks, stream);
  } else {
    if (mode != 2) launch_projected<BM, 1, N, K, 64, 256, 256, TOPK>(SGL_MARLIN_ARGS, m, blocks, stream);
    if (mode != 1) launch_projected<BM, (BM + 15) / 16, N, K, 64, 256, 256, TOPK>(SGL_MARLIN_ARGS, m, blocks, stream);
  }
}
template <int BM>
void decode_marlin(
    TV a,
    TV b,
    TV c,
    TV tmp,
    TV s,
    TV s2,
    TV locks,
    TV sorted,
    TV ids,
    TV counts,
    int topk,
    int tk,
    int tn,
    int nt,
    int blocks,
    int smem,
    int mode) {
  const cudaStream_t stream = host::LaunchKernel::resolve_device(a.device());
  auto A = (const int4*)a.data_ptr();
  auto B = (const int4*)b.data_ptr();
  auto C = (int4*)c.data_ptr();
  auto T = (int4*)tmp.data_ptr();
  auto S = (const int4*)s.data_ptr();
  auto S2 = (const uint16_t*)s2.data_ptr();
  auto L = (int*)locks.data_ptr();
  auto ST = (const int*)sorted.data_ptr();
  auto ID = (const int*)ids.data_ptr();
  auto CO = (const int*)counts.data_ptr();
  int m = a.size(0);
  if (topk == 8)
    launch_decode_marlin<BM, 8192, 4096, 8>(
        A, B, C, T, S, S2, L, ST, ID, CO, m, tk, tn, nt, blocks, smem, stream, mode);
  else
    launch_decode_marlin<BM, 4096, 4096, 1>(
        A, B, C, T, S, S2, L, ST, ID, CO, m, tk, tn, nt, blocks, smem, stream, mode);
}
}  // namespace sglang

namespace sglang::device::decode_geometry {
using namespace marlin;
typedef struct {
  int thread_k, thread_n, num_threads;
} thread_config_t;

int get_kernel_cache_size(thread_config_t const& cfg, int m_blocks) {
  const int m = 16 * m_blocks, k = cfg.thread_k, n = cfg.thread_n, a = pipe_stages * m * k * 2,
            b = pipe_stages * (k * n / 8) * 4, reduction = m * (n + 8) * 2;
  const int temporary = max(max(b, reduction), min(b, reduction) + n * 2), scales = pipe_stages * (k / 16) * n * 2;
  return temporary + a + scales + m * 4;
}

template <int BM, int TK, int TN, int NT>
auto original_kernel() {
  return marlin_moe::Marlin < bf16_t, host::kFE2M1f.id(), host::kFE4M3fn.id(), NT, (BM + 15) / 16, TN / 16, TK / 16,
         BM == 8, 4, 1, false, true, false, false, false, false > ;
}
template <int BM>
int64_t decode_geometry(int dev) {
  int mem = 0, sms = 0;
  cudaDeviceGetAttribute(&mem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  int best = 0, index = -1;
  for (int i = 0; i < 2; i++) {
    thread_config_t cfg = i == 1 ? thread_config_t{64, 128, 128}
                                 : (BM <= 16 ? thread_config_t{128, 128, 256} : thread_config_t{64, 256, 256});
    int bytes = get_kernel_cache_size(cfg, (BM + 15) / 16);
    if (bytes + 512 > mem) continue;
    cudaFuncAttributes attr;
    if (i == 1)
      cudaFuncGetAttributes(&attr, original_kernel<BM, 64, 128, 128>());
    else if constexpr (BM <= 16)
      cudaFuncGetAttributes(&attr, original_kernel<BM, 128, 128, 256>());
    else
      cudaFuncGetAttributes(&attr, original_kernel<BM, 64, 256, 256>());
    int count = std::min(255 * 1024 / (std::max(attr.numRegs, 1) * cfg.num_threads * 4), mem / (bytes + 512 + 1024));
    count = std::max(std::min(count, BM <= 16 ? 4 : 2), 1);
    if (count > best) {
      best = count;
      index = i;
    }
  }
  int smem = best > 1 ? mem / best - 1024 : mem;
  return int64_t(smem) * 100000 + sms * best * 10 + index;
}
}  // namespace sglang::device::decode_geometry

#undef SGL_MARLIN_SCALE_PAIR

#undef SGL_MARLIN_PARAMS
#undef SGL_MARLIN_ARGS
#undef SGL_MARLIN_SKIP_ROW

#undef SGL_MARLIN_DECODE_SCALE
#undef SGL_MARLIN_MMA
