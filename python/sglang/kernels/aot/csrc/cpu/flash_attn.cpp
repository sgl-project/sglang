/*****************************************************************************************
 * Copyright (C) 2025-2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 ****************************************************************************************/
#include "flash_attn.h"

#include "common.h"
#include "gemm.h"
#include "workspace.h"

// [NB]: CPU AMX FlashAttention (`flash_attn_varlen_func`)
//
//  * FA2/FA3 compatible signature & bottom-right causal mask (all-masked rows emit 0).
//
//  * Adaptive L1/L2 tiling: (BLOCK_M, BLOCK_N) in {(32, 64), (64, 512), (128, 512), (128, 1024)},
//    plus 16-element alignment on D/Dv, KV lengths, and BRGEMM N/K tails for AMX fast paths.
//
//  * cpu::Workspace (64B-aligned, 2 MB hugepage): M-invariant per-thread scratch first, then
//    varlen metadata, prepacked K/V, and Split-KV partials. Strided Q blocks with multi-KV-block
//    reuse are copied into contiguous per-thread q_buf to avoid L1D set conflicts and dTLB misses.
//
//  * Cost-model global K/V VNNI-2 prepack + GQA KV-head grouping: prepacks once when KV reuse >= 2,
//    max_seqlen_k > 64, and footprint <= 256 MB; orders compute by (head_kv_id, group_id, mb) for L2 reuse.
//
//  * Load-balanced scheduling: causal Q blocks use zigzag pairing (shortest paired with longest);
//    varlen batches additionally use FLOP-weighted prefix-sum partitioning across threads.
//
//  * Softmax (`flash_attn.h`): decoupled FP32 s_i / BF16 s_delta, 4-way AVX-512 vscalefps exp2
//    (maskz-clamped at -126 to avoid underflow assists), causal valid_n pruning, and rescale skip.
//
//  * Split-KV (`flash_attn_split_kv_impl`): for under-saturated fixed-length calls (max_seqlen_k > 512),
//    prepacks K/V once, splits KV across threads in one wave, and reduces partial (O, m, l).

namespace {

constexpr size_t kMaxPrepackBytes = 256ULL * 1024 * 1024;

// Partition [0, total_tasks) across threads by FLOP prefix sum (when q_prefix_cost is provided),
// preserving contiguous task ranges per thread for L2 KV reuse.
template <typename func_t>
inline void parallel_for_cost(
    int num_heads, int total_q_blocks, const int64_t* __restrict__ q_prefix_cost, int total_tasks, const func_t& f) {
  const int64_t head_cost = (q_prefix_cost != nullptr && total_q_blocks > 0) ? q_prefix_cost[total_q_blocks] : 0;
  const int64_t total_cost = static_cast<int64_t>(num_heads) * head_cost;
  if (total_cost <= 0) {
    parallel_for(total_tasks, f);
    return;
  }

  const int num_threads = at::get_num_threads();
  auto task_at_cost = [&](int64_t target) -> int {
    if (target <= 0) {
      return 0;
    }
    if (target >= total_cost) {
      return total_tasks;
    }
    int64_t h = target / head_cost;
    int64_t rem = target % head_cost;
    int qb = static_cast<int>(std::lower_bound(q_prefix_cost, q_prefix_cost + total_q_blocks + 1, rem) - q_prefix_cost);
    if (qb > 0 && (q_prefix_cost[qb] - rem) > (rem - q_prefix_cost[qb - 1])) {
      --qb;
    }
    return std::min<int>(static_cast<int>(h) * total_q_blocks + qb, total_tasks);
  };

  parallel_for(num_threads, [&](int raw_begin, int raw_end) {
    const int begin = (raw_begin == 0) ? 0 : task_at_cost((total_cost * raw_begin) / num_threads);
    const int end = (raw_end == num_threads) ? total_tasks : task_at_cost((total_cost * raw_end) / num_threads);
    if (begin < end) {
      f(begin, end);
    }
  });
}

template <typename scalar_t, int BLOCK_M, int BLOCK_N, bool IS_VARLEN, bool USE_PREPACK>
void flash_attn_kernel_impl(
    scalar_t* __restrict__ out,
    const scalar_t* __restrict__ q,
    const scalar_t* __restrict__ k,
    const scalar_t* __restrict__ v,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ cu_seqlens_k,
    void* __restrict__ buffer,
    const int32_t* __restrict__ q_indices,
    const int64_t* __restrict__ q_prefix_cost,
    const int32_t* __restrict__ kv_indices,
    const int64_t* __restrict__ kv_seq_offsets,
    scalar_t* __restrict__ k_packed,
    scalar_t* __restrict__ v_packed,
    int total_q_blocks,
    int total_kv_blocks,
    int64_t total_kv_padded_tokens,
    int fixed_seqlen_q,
    int fixed_seqlen_k,
    int batches,
    int num_heads,
    int num_heads_kv,
    int head_size,
    int head_size_v,
    int q_strideM,
    int q_strideH,
    int k_strideN,
    int k_strideH,
    int v_strideN,
    int v_strideH,
    int o_strideM,
    int o_strideH,
    float sm_scale,
    size_t buffer_size_per_thread,
    bool causal) {
  const int padded_head_size = (head_size + 15) & ~15;
  const int padded_head_size_v = (head_size_v + 15) & ~15;
  const bool pad_d = (head_size != padded_head_size);
  const int ldb_tmp = std::max(padded_head_size, padded_head_size_v);

  const int num_groups = num_heads / num_heads_kv;
  TORCH_CHECK(num_groups * num_heads_kv == num_heads);

  // Pad per-sequence KV length to multiple of 16 so prepacked K/V rows stay 64B-aligned
  // and avoid oneDNN AMX BRGEMM odd-ldb slow paths (e.g. SigLIP2 tail kv_block_len=217).
  const int64_t fixed_kv_padded_seqlen = (static_cast<int64_t>(fixed_seqlen_k) + 15) & ~int64_t(15);

  // Phase 1: Parallel single-pass K/V VNNI-2 prepacking (when cost model selects prepack)
  if constexpr (USE_PREPACK) {
    const int nb_per_seq = IS_VARLEN ? 0 : div_up(fixed_seqlen_k, BLOCK_N);
    parallel_for(num_heads_kv * total_kv_blocks, [&](int begin, int end) {
      int head_kv_id{0}, kv_blk{0};
      data_index_init(begin, head_kv_id, num_heads_kv, kv_blk, total_kv_blocks);

      for (int i = begin; i < end; ++i) {
        int32_t bs;
        int nb;
        int64_t seq_k_start_loc;
        int seqlen_k;
        int64_t kv_seq_off;
        if constexpr (IS_VARLEN) {
          bs = kv_indices[kv_blk * 2 + 0];
          nb = kv_indices[kv_blk * 2 + 1];
          seq_k_start_loc = cu_seqlens_k[bs];
          seqlen_k = cu_seqlens_k[bs + 1] - cu_seqlens_k[bs];
          kv_seq_off = kv_seq_offsets[bs];
        } else {
          bs = kv_blk / nb_per_seq;
          nb = kv_blk % nb_per_seq;
          seq_k_start_loc = static_cast<int64_t>(bs) * fixed_seqlen_k;
          seqlen_k = fixed_seqlen_k;
          kv_seq_off = static_cast<int64_t>(bs) * fixed_kv_padded_seqlen;
        }

        const int n = nb * BLOCK_N;
        const int kv_block_len = std::min(BLOCK_N, seqlen_k - n);
        const int k_ldb = (kv_block_len + 15) & ~15;

        scalar_t* __restrict__ k_dst =
            k_packed + (static_cast<int64_t>(head_kv_id) * total_kv_padded_tokens + kv_seq_off + n) * padded_head_size;
        pack_vnni<scalar_t>(
            /*    dst */ k_dst,
            /*    src */ k + (seq_k_start_loc + n) * k_strideN + head_kv_id * k_strideH,
            /*     N  */ kv_block_len,
            /*     K  */ head_size,
            /* ld_src */ k_strideN,
            /* ld_dst */ k_ldb);
        if (pad_d) {
          fill_stub(k_dst + static_cast<int64_t>(head_size) * k_ldb, 0.f, (padded_head_size - head_size) * k_ldb);
        }

        scalar_t* __restrict__ v_dst =
            v_packed +
            (static_cast<int64_t>(head_kv_id) * total_kv_padded_tokens + kv_seq_off + n) * padded_head_size_v;
        pack_vnni2<scalar_t>(
            /*    dst */ v_dst,
            /*    src */ v + (seq_k_start_loc + n) * v_strideN + head_kv_id * v_strideH,
            /*     K  */ kv_block_len,
            /*     N  */ head_size_v,
            /* ld_src */ v_strideN,
            /* ld_dst */ padded_head_size_v);
        // Zero-pad tail V rows to multiple of 16 (matching k_ldb) so P @ V BRGEMM K stays 16-aligned.
        if (kv_block_len < k_ldb) {
          const int64_t packed_rows = (kv_block_len + 1) >> 1;
          const int64_t target_rows = k_ldb >> 1;
          if (packed_rows < target_rows) {
            fill_stub(
                v_dst + packed_rows * padded_head_size_v * 2,
                0.f,
                (target_rows - packed_rows) * padded_head_size_v * 2);
          }
        }

        data_index_step(head_kv_id, num_heads_kv, kv_blk, total_kv_blocks);
      }
    });
  }

  // Phase 2: Attention compute
  // Order loop dimensions so consecutive tasks on the same core share head_kv_id
  // across GQA query groups and Q blocks, maximizing L2 residency of K/V.
  const int mb_per_seq = IS_VARLEN ? 0 : div_up(fixed_seqlen_q, BLOCK_M);
  const int total_tasks = IS_VARLEN ? (num_heads * total_q_blocks) : (batches * num_heads * mb_per_seq);

  parallel_for_cost(
      num_heads, total_q_blocks, IS_VARLEN ? q_prefix_cost : nullptr, total_tasks, [&](int begin, int end) {
        int bs{0}, head_kv_id{0}, group_id{0}, mb{0};
        if constexpr (IS_VARLEN) {
          data_index_init(begin, head_kv_id, num_heads_kv, group_id, num_groups, mb, total_q_blocks);
        } else {
          data_index_init(begin, bs, batches, head_kv_id, num_heads_kv, group_id, num_groups, mb, mb_per_seq);
        }

        int tid = get_thread_num();
        // Separate s_i (FP32) and s_delta (scalar_t) to avoid store-forwarding stalls during softmax.
        float* __restrict__ s_i = reinterpret_cast<float*>(static_cast<char*>(buffer) + tid * buffer_size_per_thread);

        // v_prime: [BLOCK_M, padded_head_size_v]
        float* __restrict__ v_prime = s_i + BLOCK_M * BLOCK_N;

        // s_delta: [BLOCK_M, BLOCK_N]
        scalar_t* __restrict__ s_delta = reinterpret_cast<scalar_t*>(v_prime + BLOCK_M * padded_head_size_v);

        // q_buf: [BLOCK_M, padded_head_size] (used when head_size % 16 != 0, or to pack strided Q for multi-KV-block
        // reuse)
        const bool alloc_q_buf = pad_d || (q_strideM > padded_head_size);
        scalar_t* __restrict__ q_buf = alloc_q_buf ? (s_delta + BLOCK_M * BLOCK_N) : nullptr;

        // Btmp: [BLOCK_N, max(padded_head_size, padded_head_size_v)] (only needed when !USE_PREPACK)
        scalar_t* __restrict__ Btmp =
            USE_PREPACK ? nullptr
                        : (alloc_q_buf ? (q_buf + BLOCK_M * padded_head_size) : (s_delta + BLOCK_M * BLOCK_N));
        if constexpr (!USE_PREPACK) {
          fill_stub(Btmp, 0.f, BLOCK_N * ldb_tmp);
        }

        alignas(64) float s_prime[BLOCK_M];
        alignas(64) float m_prime[BLOCK_M];

        for (int i = begin; i < end; ++i) {
          const int head_id = head_kv_id * num_groups + group_id;

          int64_t seq_q_start_loc;
          int64_t seq_k_start_loc;
          int seqlen_q;
          int seqlen_k;
          int m;
          int64_t kv_seq_off;

          if constexpr (IS_VARLEN) {
            int32_t cur_bs = q_indices[mb * 2 + 0];
            seq_q_start_loc = cu_seqlens_q[cur_bs];
            seq_k_start_loc = cu_seqlens_k[cur_bs];
            seqlen_q = cu_seqlens_q[cur_bs + 1] - cu_seqlens_q[cur_bs];
            seqlen_k = cu_seqlens_k[cur_bs + 1] - cu_seqlens_k[cur_bs];
            m = q_indices[mb * 2 + 1] * BLOCK_M;
            kv_seq_off = USE_PREPACK ? kv_seq_offsets[cur_bs] : 0;
          } else {
            seq_q_start_loc = static_cast<int64_t>(bs) * fixed_seqlen_q;
            seq_k_start_loc = static_cast<int64_t>(bs) * fixed_seqlen_k;
            seqlen_q = fixed_seqlen_q;
            seqlen_k = fixed_seqlen_k;
            // Pair shortest and longest Q blocks on adjacent indices for causal load balance.
            const int mb_idx = causal ? ((mb & 1) ? (mb_per_seq - 1 - (mb >> 1)) : (mb >> 1)) : mb;
            m = mb_idx * BLOCK_M;
            kv_seq_off = USE_PREPACK ? static_cast<int64_t>(bs) * fixed_kv_padded_seqlen : 0;
          }

          const int m_size = std::min(BLOCK_M, seqlen_q - m);
          assert(m_size > 0);

          // Tri Dao FA2/FA3 bottom-right causal alignment: query row attends to k <= row + (seqlen_k - seqlen_q).
          const int causal_offset = seqlen_k - seqlen_q;
          const int num_keys = causal ? std::min(m + m_size + causal_offset, seqlen_k) : seqlen_k;

          const scalar_t* __restrict__ q_src = q + (seq_q_start_loc + m) * q_strideM + head_id * q_strideH;
          const scalar_t* __restrict__ q_ptr = q_src;
          int q_lda = q_strideM;
          if (pad_d || (alloc_q_buf && num_keys > BLOCK_N)) {
            const int d_pad_tail = padded_head_size - head_size;
            for (int row = 0; row < m_size; ++row) {
              scalar_t* __restrict__ dst_row = q_buf + row * padded_head_size;
              std::memcpy(dst_row, q_src + row * q_strideM, static_cast<size_t>(head_size) * sizeof(scalar_t));
              if (pad_d) {
                fill_stub(dst_row + head_size, 0.f, d_pad_tail);
              }
            }
            q_ptr = q_buf;
            q_lda = padded_head_size;
          }

          fill_stub(v_prime, 0.f, m_size * padded_head_size_v);
          fill_stub(s_prime, 0.f, m_size);
          fill_stub(m_prime, -std::numeric_limits<scalar_t>::infinity(), m_size);

          for (int n = 0; n < num_keys; n += BLOCK_N) {
            const int n_size = std::min(BLOCK_N, num_keys - n);
            // Pad BRGEMM N (Q @ K) and K (P @ V) to multiple of 16 (<= BLOCK_N) to avoid oneDNN
            // odd/unaligned tail slow paths; softmax and causal masking only consume n_size columns.
            const int padded_n_size = (n_size + 15) & ~15;

            const scalar_t* __restrict__ k_blk_ptr;
            int k_ldb;
            if constexpr (USE_PREPACK) {
              const int kv_block_len = std::min(BLOCK_N, seqlen_k - n);
              k_ldb = (kv_block_len + 15) & ~15;
              k_blk_ptr = k_packed + (static_cast<int64_t>(head_kv_id) * total_kv_padded_tokens + kv_seq_off + n) *
                                         padded_head_size;
            } else {
              k_ldb = padded_n_size;
              pack_vnni<scalar_t>(
                  /*    dst */ Btmp,
                  /*    src */ k + (seq_k_start_loc + n) * k_strideN + head_kv_id * k_strideH,
                  /*     N  */ n_size,
                  /*     K  */ head_size,
                  /* ld_src */ k_strideN,
                  /* ld_dst */ k_ldb);
              if (pad_d) {
                fill_stub(Btmp + static_cast<int64_t>(head_size) * k_ldb, 0.f, (padded_head_size - head_size) * k_ldb);
              }
              k_blk_ptr = Btmp;
            }

            // calculate s_i <- Q @ K
            at::native::cpublas::brgemm(
                /* M     */ m_size,
                /* N     */ padded_n_size,
                /* K     */ padded_head_size,
                /* lda   */ q_lda,
                /* ldb   */ k_ldb,
                /* ldc   */ BLOCK_N,
                /* add_C */ false,
                /* A     */ q_ptr,
                /* B     */ k_blk_ptr,
                /* C     */ s_i);

            const bool is_causal_block = causal && (n + n_size - 1 > m + causal_offset);
            const bool is_first = (n == 0);
            for (int row = 0; row < m_size; ++row) {
              const int valid_n =
                  is_causal_block ? std::min(n_size, std::max(0, m + row + causal_offset - n + 1)) : n_size;
              flash_attn_softmax<scalar_t, BLOCK_M, BLOCK_N>::apply(
                  s_i,
                  s_delta,
                  v_prime,
                  s_prime,
                  m_prime,
                  m_size,
                  valid_n,
                  padded_n_size,
                  padded_head_size_v,
                  sm_scale,
                  row,
                  is_first);
            }

            const scalar_t* __restrict__ v_blk_ptr;
            if constexpr (USE_PREPACK) {
              v_blk_ptr = v_packed + (static_cast<int64_t>(head_kv_id) * total_kv_padded_tokens + kv_seq_off + n) *
                                         padded_head_size_v;
            } else {
              pack_vnni2<scalar_t>(
                  /*    dst */ Btmp,
                  /*    src */ v + (seq_k_start_loc + n) * v_strideN + head_kv_id * v_strideH,
                  /*     K  */ n_size,
                  /*     N  */ head_size_v,
                  /* ld_src */ v_strideN,
                  /* ld_dst */ padded_head_size_v);
              v_blk_ptr = Btmp;
            }

            // calculate V' <- s_delta @ V + V'
            at::native::cpublas::brgemm(
                /* M     */ m_size,
                /* N     */ padded_head_size_v,
                /* K     */ padded_n_size,
                /* lda   */ BLOCK_N,
                /* ldb   */ padded_head_size_v,
                /* ldc   */ padded_head_size_v,
                /* add_C */ n > 0,
                /* A     */ s_delta,
                /* B     */ v_blk_ptr,
                /* C     */ v_prime);
          }  // loop with seqlen_k

          scalar_t* __restrict__ out_ptr = out + (seq_q_start_loc + m) * o_strideM + head_id * o_strideH;
          for (int row = 0; row < m_size; ++row) {
            float s = s_prime[row] > 0.f ? 1.f / s_prime[row] : 0.f;
            copy_stub<scalar_t>(out_ptr + row * o_strideM, v_prime + row * padded_head_size_v, s, head_size_v);
          }

          if constexpr (IS_VARLEN) {
            data_index_step(head_kv_id, num_heads_kv, group_id, num_groups, mb, total_q_blocks);
          } else {
            data_index_step(bs, batches, head_kv_id, num_heads_kv, group_id, num_groups, mb, mb_per_seq);
          }
        }
        at::native::cpublas::brgemm_release();
      });
}

// Split-KV path for under-saturated fixed-length calls (batches * num_heads * MB < num_threads).
// Prepacks K/V once in parallel (avoiding GQA/Q-block repack amplification), splits the KV sequence
// across num_splits workers in a single wave, then reduces partial (O, m, l).
template <typename scalar_t, int BLOCK_M, int BLOCK_N>
void flash_attn_split_kv_impl(
    scalar_t* __restrict__ out,
    const scalar_t* __restrict__ q,
    const scalar_t* __restrict__ k,
    const scalar_t* __restrict__ v,
    void* __restrict__ buffer,
    scalar_t* __restrict__ k_packed,
    scalar_t* __restrict__ v_packed,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int seqlen_q,
    int seqlen_k,
    int batches,
    int num_heads,
    int num_heads_kv,
    int head_size,
    int head_size_v,
    int q_strideM,
    int q_strideH,
    int k_strideN,
    int k_strideH,
    int v_strideN,
    int v_strideH,
    int o_strideM,
    int o_strideH,
    float sm_scale,
    size_t buffer_size_per_thread,
    int num_splits,
    bool causal) {
  const int padded_head_size = (head_size + 15) & ~15;
  const int padded_head_size_v = (head_size_v + 15) & ~15;
  const bool pad_d = (head_size != padded_head_size);
  const int num_groups = num_heads / num_heads_kv;
  const int mb_per_seq = div_up(seqlen_q, BLOCK_M);
  const int total_kv_blocks = div_up(seqlen_k, BLOCK_N);
  const int64_t kv_padded_seqlen = (static_cast<int64_t>(seqlen_k) + 15) & ~int64_t(15);
  const int64_t total_kv_padded_tokens = static_cast<int64_t>(batches) * kv_padded_seqlen;
  const int kv_per_split = div_up(total_kv_blocks, num_splits) * BLOCK_N;
  const int causal_offset = seqlen_k - seqlen_q;

  // Phase 1: Parallel single-pass K/V VNNI-2 prepacking across [batches, num_heads_kv, total_kv_blocks]
  parallel_for(batches * num_heads_kv * total_kv_blocks, [&](int begin, int end) {
    int bs{0}, head_kv_id{0}, nb{0};
    data_index_init(begin, bs, batches, head_kv_id, num_heads_kv, nb, total_kv_blocks);

    for (int i = begin; i < end; ++i) {
      const int64_t seq_k_start_loc = static_cast<int64_t>(bs) * seqlen_k;
      const int64_t kv_seq_off = static_cast<int64_t>(bs) * kv_padded_seqlen;
      const int n = nb * BLOCK_N;
      const int kv_block_len = std::min(BLOCK_N, seqlen_k - n);
      const int k_ldb = (kv_block_len + 15) & ~15;

      scalar_t* __restrict__ k_dst =
          k_packed + (static_cast<int64_t>(head_kv_id) * total_kv_padded_tokens + kv_seq_off + n) * padded_head_size;
      pack_vnni<scalar_t>(
          /*    dst */ k_dst,
          /*    src */ k + (seq_k_start_loc + n) * k_strideN + head_kv_id * k_strideH,
          /*     N  */ kv_block_len,
          /*     K  */ head_size,
          /* ld_src */ k_strideN,
          /* ld_dst */ k_ldb);
      if (pad_d) {
        fill_stub(k_dst + static_cast<int64_t>(head_size) * k_ldb, 0.f, (padded_head_size - head_size) * k_ldb);
      }

      scalar_t* __restrict__ v_dst =
          v_packed + (static_cast<int64_t>(head_kv_id) * total_kv_padded_tokens + kv_seq_off + n) * padded_head_size_v;
      pack_vnni2<scalar_t>(
          /*    dst */ v_dst,
          /*    src */ v + (seq_k_start_loc + n) * v_strideN + head_kv_id * v_strideH,
          /*     K  */ kv_block_len,
          /*     N  */ head_size_v,
          /* ld_src */ v_strideN,
          /* ld_dst */ padded_head_size_v);
      if (kv_block_len < k_ldb) {
        const int64_t packed_rows = (kv_block_len + 1) >> 1;
        const int64_t target_rows = k_ldb >> 1;
        if (packed_rows < target_rows) {
          fill_stub(
              v_dst + packed_rows * padded_head_size_v * 2, 0.f, (target_rows - packed_rows) * padded_head_size_v * 2);
        }
      }

      data_index_step(bs, batches, head_kv_id, num_heads_kv, nb, total_kv_blocks);
    }
  });

  // Phase 2: Parallel over [batches, num_heads_kv, num_groups, mb_per_seq, num_splits]
  const int total_tasks = batches * num_heads * mb_per_seq * num_splits;
  parallel_for(total_tasks, [&](int begin, int end) {
    int bs{0}, head_kv_id{0}, group_id{0}, mb{0}, split{0};
    data_index_init(
        begin, bs, batches, head_kv_id, num_heads_kv, group_id, num_groups, mb, mb_per_seq, split, num_splits);

    int tid = get_thread_num();
    float* __restrict__ s_i = reinterpret_cast<float*>(static_cast<char*>(buffer) + tid * buffer_size_per_thread);
    float* __restrict__ v_prime = s_i + BLOCK_M * BLOCK_N;
    scalar_t* __restrict__ s_delta = reinterpret_cast<scalar_t*>(v_prime + BLOCK_M * padded_head_size_v);
    scalar_t* __restrict__ q_pad = pad_d ? (s_delta + BLOCK_M * BLOCK_N) : nullptr;

    alignas(64) float s_prime[BLOCK_M];
    alignas(64) float m_prime[BLOCK_M];

    for (int i = begin; i < end; ++i) {
      const int head_id = head_kv_id * num_groups + group_id;
      const int64_t seq_q_start_loc = static_cast<int64_t>(bs) * seqlen_q;
      const int64_t kv_seq_off = static_cast<int64_t>(bs) * kv_padded_seqlen;
      const int m = mb * BLOCK_M;
      const int m_size = std::min(BLOCK_M, seqlen_q - m);
      const int num_keys = causal ? std::min(m + m_size + causal_offset, seqlen_k) : seqlen_k;
      const int k_start = split * kv_per_split;
      const int k_end = std::min(k_start + kv_per_split, num_keys);

      const int64_t row_base = ((static_cast<int64_t>(bs) * num_heads + head_id) * seqlen_q + m) * num_splits;
      if (k_start >= k_end) {
        for (int row = 0; row < m_size; ++row) {
          partial_m[row_base + static_cast<int64_t>(row) * num_splits + split] =
              -std::numeric_limits<float>::infinity();
          partial_l[row_base + static_cast<int64_t>(row) * num_splits + split] = 0.f;
        }
        data_index_step(bs, batches, head_kv_id, num_heads_kv, group_id, num_groups, mb, mb_per_seq, split, num_splits);
        continue;
      }

      const scalar_t* __restrict__ q_src = q + (seq_q_start_loc + m) * q_strideM + head_id * q_strideH;
      const scalar_t* __restrict__ q_ptr = q_src;
      int q_lda = q_strideM;
      if (pad_d) {
        const int d_pad_tail = padded_head_size - head_size;
        for (int row = 0; row < m_size; ++row) {
          scalar_t* __restrict__ dst_row = q_pad + row * padded_head_size;
          std::memcpy(dst_row, q_src + row * q_strideM, static_cast<size_t>(head_size) * sizeof(scalar_t));
          fill_stub(dst_row + head_size, 0.f, d_pad_tail);
        }
        q_ptr = q_pad;
        q_lda = padded_head_size;
      }

      fill_stub(v_prime, 0.f, m_size * padded_head_size_v);
      fill_stub(s_prime, 0.f, m_size);
      fill_stub(m_prime, -std::numeric_limits<float>::infinity(), m_size);

      for (int n = k_start; n < k_end; n += BLOCK_N) {
        const int n_size = std::min(BLOCK_N, k_end - n);
        const int padded_n_size = (n_size + 15) & ~15;
        const int kv_block_len = std::min(BLOCK_N, seqlen_k - n);
        const int k_ldb = (kv_block_len + 15) & ~15;
        const scalar_t* __restrict__ k_blk_ptr =
            k_packed + (static_cast<int64_t>(head_kv_id) * total_kv_padded_tokens + kv_seq_off + n) * padded_head_size;

        at::native::cpublas::brgemm(
            /* M     */ m_size,
            /* N     */ padded_n_size,
            /* K     */ padded_head_size,
            /* lda   */ q_lda,
            /* ldb   */ k_ldb,
            /* ldc   */ BLOCK_N,
            /* add_C */ false,
            /* A     */ q_ptr,
            /* B     */ k_blk_ptr,
            /* C     */ s_i);

        const bool is_causal_block = causal && (n + n_size - 1 > m + causal_offset);
        const bool is_first = (n == k_start);
        for (int row = 0; row < m_size; ++row) {
          const int valid_n = is_causal_block ? std::min(n_size, std::max(0, m + row + causal_offset - n + 1)) : n_size;
          flash_attn_softmax<scalar_t, BLOCK_M, BLOCK_N>::apply(
              s_i,
              s_delta,
              v_prime,
              s_prime,
              m_prime,
              m_size,
              valid_n,
              padded_n_size,
              padded_head_size_v,
              sm_scale,
              row,
              is_first);
        }

        const scalar_t* __restrict__ v_blk_ptr =
            v_packed +
            (static_cast<int64_t>(head_kv_id) * total_kv_padded_tokens + kv_seq_off + n) * padded_head_size_v;

        at::native::cpublas::brgemm(
            /* M     */ m_size,
            /* N     */ padded_head_size_v,
            /* K     */ padded_n_size,
            /* lda   */ BLOCK_N,
            /* ldb   */ padded_head_size_v,
            /* ldc   */ padded_head_size_v,
            /* add_C */ !is_first,
            /* A     */ s_delta,
            /* B     */ v_blk_ptr,
            /* C     */ v_prime);
      }

      for (int row = 0; row < m_size; ++row) {
        const int64_t slot = row_base + static_cast<int64_t>(row) * num_splits + split;
        partial_m[slot] = m_prime[row];
        partial_l[slot] = s_prime[row];
        std::memcpy(
            partial_o + slot * padded_head_size_v,
            v_prime + row * padded_head_size_v,
            static_cast<size_t>(head_size_v) * sizeof(float));
      }

      data_index_step(bs, batches, head_kv_id, num_heads_kv, group_id, num_groups, mb, mb_per_seq, split, num_splits);
    }
    at::native::cpublas::brgemm_release();
  });

  // Phase 3: LSE reduction across num_splits into output
  parallel_for(batches * num_heads * seqlen_q, [&](int begin, int end) {
    int bs{0}, head_id{0}, row{0};
    data_index_init(begin, bs, batches, head_id, num_heads, row, seqlen_q);

    for (int i = begin; i < end; ++i) {
      const int64_t row_base = ((static_cast<int64_t>(bs) * num_heads + head_id) * seqlen_q + row) * num_splits;
      float global_m = -std::numeric_limits<float>::infinity();
      for (int s = 0; s < num_splits; ++s) {
        global_m = std::max(global_m, partial_m[row_base + s]);
      }

      scalar_t* __restrict__ out_ptr =
          out + (static_cast<int64_t>(bs) * seqlen_q + row) * o_strideM + head_id * o_strideH;
      if (global_m == -std::numeric_limits<float>::infinity()) {
        fill_stub(out_ptr, 0.f, head_size_v);
        data_index_step(bs, batches, head_id, num_heads, row, seqlen_q);
        continue;
      }

      float global_l = 0.f;
      // Stack-friendly weights for typical split counts (num_splits <= num_threads)
      constexpr int kMaxStackSplits = 128;
      alignas(64) float stack_w[kMaxStackSplits];
      std::vector<float> heap_w;
      float* __restrict__ w = stack_w;
      if (num_splits > kMaxStackSplits) {
        heap_w.resize(num_splits);
        w = heap_w.data();
      }
      for (int s = 0; s < num_splits; ++s) {
        const float ms = partial_m[row_base + s];
        const float ws = (ms == -std::numeric_limits<float>::infinity()) ? 0.f : std::exp(ms - global_m);
        w[s] = ws;
        global_l += ws * partial_l[row_base + s];
      }

      alignas(64) float acc[512];
      std::vector<float> heap_acc;
      float* __restrict__ acc_ptr = acc;
      if (head_size_v > 512) {
        heap_acc.resize(head_size_v);
        acc_ptr = heap_acc.data();
      }
      fill_stub(acc_ptr, 0.f, head_size_v);
      for (int s = 0; s < num_splits; ++s) {
        const float ws = w[s];
        if (ws == 0.f) {
          continue;
        }
        const float* __restrict__ po = partial_o + (row_base + s) * padded_head_size_v;
        for (int d = 0; d < head_size_v; ++d) {
          acc_ptr[d] += ws * po[d];
        }
      }
      const float inv_l = global_l > 0.f ? 1.f / global_l : 0.f;
      copy_stub<scalar_t>(out_ptr, acc_ptr, inv_l, head_size_v);

      data_index_step(bs, batches, head_id, num_heads, row, seqlen_q);
    }
  });
}

}  // anonymous namespace

template <typename index_t>
inline bool has_varlen_sequences(
    const at::Tensor& cu_seqlens_q,
    const at::Tensor& cu_seqlens_k,
    int batches,
    index_t max_seqlen_q,
    index_t max_seqlen_k) {
  const index_t* cu_seqlens_q_data = cu_seqlens_q.data_ptr<index_t>();
  const index_t* cu_seqlens_k_data = cu_seqlens_k.data_ptr<index_t>();

  for (int bs = 0; bs < batches; ++bs) {
    index_t seqlen_q = cu_seqlens_q_data[bs + 1] - cu_seqlens_q_data[bs];
    index_t seqlen_k = cu_seqlens_k_data[bs + 1] - cu_seqlens_k_data[bs];
    if (seqlen_q != max_seqlen_q || seqlen_k != max_seqlen_k) {
      return true;
    }
  }
  return false;
}

template <int BLOCK_M, int BLOCK_N>
inline size_t per_thread_buffer_bytes(int padded_head_size, int padded_head_size_v, bool pad_d, bool use_prepack) {
  static_assert(BLOCK_M <= BLOCK_N, "Make sure BLOCK_M <= BLOCK_N to prevent buffer overflows during causal masking");
  const size_t qpad_bytes = pad_d ? static_cast<size_t>(BLOCK_M) * padded_head_size * sizeof(uint16_t) : 0;
  const size_t btmp_bytes =
      use_prepack ? 0
                  : static_cast<size_t>(BLOCK_N) * std::max(padded_head_size, padded_head_size_v) * sizeof(uint16_t);
  const size_t raw_bytes =
      /* s_i     */ static_cast<size_t>(BLOCK_M) * BLOCK_N * sizeof(float) +
      /* v_prime */ static_cast<size_t>(BLOCK_M) * padded_head_size_v * sizeof(float) +
      /* s_delta */ static_cast<size_t>(BLOCK_M) * BLOCK_N * sizeof(uint16_t) +
      /* q_pad   */ qpad_bytes +
      /* Btmp    */ btmp_bytes;
  return cpu::align_up_bytes(raw_bytes, cpu::kWorkspaceAlign);
}

// [NOTE]: `flash_attn_varlen_func` AMX kernel
//
//   q: [num_tokens, num_heads, head_size]
//   k: [num_tokens, num_heads_kv, head_size]
//   v: [num_tokens, num_heads_kv, head_size_v]
//   cu_seqlens_q: [num_seqs + 1]
//   cu_seqlens_k: [num_seqs + 1]
//   out: [num_tokens, num_heads, head_size_v]
//
at::Tensor flash_attn_varlen_func(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& cu_seqlens_q,
    const at::Tensor& cu_seqlens_k,
    const std::optional<int64_t>& max_seqlen_q_opt,
    const std::optional<int64_t>& max_seqlen_k_opt,
    const std::optional<at::Tensor>& seqused_q,
    const std::optional<at::Tensor>& seqused_k,
    const std::optional<at::Tensor>& page_table,
    const std::optional<double>& softmax_scale,
    bool causal,
    const std::optional<at::Tensor>& qv,
    const std::optional<at::Tensor>& q_descale,
    const std::optional<at::Tensor>& k_descale,
    const std::optional<at::Tensor>& v_descale,
    const std::optional<at::IntArrayRef>& window_size,
    int64_t attention_chunk,
    double softcap,
    int64_t num_splits,
    const std::optional<bool>& /*pack_gqa*/,
    bool only_qv,
    int64_t /*sm_margin*/,
    bool return_softmax_lse,
    const std::optional<at::Tensor>& sinks,
    const std::optional<at::Tensor>& out_opt) {
  // Check unsupported Tri Dao FA2/FA3 parameters at entry
  TORCH_CHECK(!seqused_q.has_value(), "flash_attn_varlen_func (CPU): seqused_q is not supported");
  TORCH_CHECK(!seqused_k.has_value(), "flash_attn_varlen_func (CPU): seqused_k is not supported");
  TORCH_CHECK(!page_table.has_value(), "flash_attn_varlen_func (CPU): page_table is not supported");
  TORCH_CHECK(!qv.has_value(), "flash_attn_varlen_func (CPU): qv is not supported");
  TORCH_CHECK(
      !q_descale.has_value() && !k_descale.has_value() && !v_descale.has_value(),
      "flash_attn_varlen_func (CPU): FP8 descale tensors are not supported");
  if (window_size.has_value()) {
    const auto& ws = window_size.value();
    TORCH_CHECK(
        ws.size() == 2 && ws[0] == -1 && ws[1] == -1,
        "flash_attn_varlen_func (CPU): sliding window_size is not supported, expected (-1, -1)");
  }
  TORCH_CHECK(attention_chunk == 0, "flash_attn_varlen_func (CPU): attention_chunk is not supported");
  TORCH_CHECK(softcap == 0.0, "flash_attn_varlen_func (CPU): softcap is not supported");
  TORCH_CHECK(
      num_splits == 0 || num_splits == 1,
      "flash_attn_varlen_func (CPU): num_splits > 1 is not supported, got ",
      num_splits);
  TORCH_CHECK(!only_qv, "flash_attn_varlen_func (CPU): only_qv=True is not supported");
  TORCH_CHECK(!return_softmax_lse, "flash_attn_varlen_func (CPU): return_softmax_lse=True is not supported");
  TORCH_CHECK(!sinks.has_value(), "flash_attn_varlen_func (CPU): sinks is not supported");

  CHECK_LAST_DIM_CONTIGUOUS_INPUT(q);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(k);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(v);
  CHECK_DIM(3, q);
  CHECK_DIM(3, k);
  CHECK_DIM(3, v);
  CHECK_INPUT(cu_seqlens_q);
  CHECK_INPUT(cu_seqlens_k);
  CHECK_EQ(cu_seqlens_q.scalar_type(), at::kInt);
  CHECK_EQ(cu_seqlens_k.scalar_type(), at::kInt);

  int num_seqs = cu_seqlens_q.size(0) - 1;
  int num_tokens = q.size(0);
  int num_heads = q.size(1);
  int num_heads_kv = k.size(1);
  int head_size = q.size(2);
  int head_size_v = v.size(2);

  // strides for q, k and v
  int q_strideM = q.stride(0);
  int q_strideH = q.stride(1);
  int k_strideN = k.stride(0);
  int k_strideH = k.stride(1);
  int v_strideN = v.stride(0);
  int v_strideH = v.stride(1);

  // check sizes
  CHECK_EQ(k.size(2), head_size);
  CHECK_EQ(v.size(1), num_heads_kv);
  CHECK_EQ(cu_seqlens_k.size(0), num_seqs + 1);

  // D and DV need to be even as we transpose by 512-bit
  TORCH_CHECK(head_size % 2 == 0, "invalid head_size ", head_size);
  TORCH_CHECK(head_size_v % 2 == 0, "invalid head_size_v ", head_size_v);

  at::Tensor out;
  if (out_opt.has_value()) {
    out = out_opt.value();
    CHECK_LAST_DIM_CONTIGUOUS_INPUT(out);
    CHECK_DIM(3, out);
    CHECK_EQ(out.size(0), num_tokens);
    CHECK_EQ(out.size(1), num_heads);
    CHECK_EQ(out.size(2), head_size_v);
    CHECK_EQ(out.scalar_type(), q.scalar_type());
  } else {
    out = at::empty({num_tokens, num_heads, head_size_v}, q.options());
  }
  int o_strideM = out.stride(0);
  int o_strideH = out.stride(1);

  if (num_seqs == 0 || num_tokens == 0) {
    return out;
  }

  // Compute max_seqlen_q / max_seqlen_k when omitted
  int64_t max_seqlen_q = 0;
  int64_t max_seqlen_k = 0;
  if (max_seqlen_q_opt.has_value() && max_seqlen_k_opt.has_value()) {
    max_seqlen_q = max_seqlen_q_opt.value();
    max_seqlen_k = max_seqlen_k_opt.value();
  } else {
    const int32_t* cu_q_ptr = cu_seqlens_q.data_ptr<int32_t>();
    const int32_t* cu_k_ptr = cu_seqlens_k.data_ptr<int32_t>();
    for (int bs = 0; bs < num_seqs; ++bs) {
      max_seqlen_q = std::max<int64_t>(max_seqlen_q, cu_q_ptr[bs + 1] - cu_q_ptr[bs]);
      max_seqlen_k = std::max<int64_t>(max_seqlen_k, cu_k_ptr[bs + 1] - cu_k_ptr[bs]);
    }
    if (max_seqlen_q_opt.has_value()) {
      max_seqlen_q = max_seqlen_q_opt.value();
    }
    if (max_seqlen_k_opt.has_value()) {
      max_seqlen_k = max_seqlen_k_opt.value();
    }
  }

  // softmax scale
  double _sm_scale =
      softmax_scale.has_value() ? softmax_scale.value() : 1.0 / std::sqrt(static_cast<double>(head_size));

  // check whether the batch has variant lengths
  const bool is_varlen =
      has_varlen_sequences<int32_t>(cu_seqlens_q, cu_seqlens_k, num_seqs, max_seqlen_q, max_seqlen_k);

  int num_threads = at::get_num_threads();
  const int32_t* cu_q_ptr = cu_seqlens_q.data_ptr<int32_t>();
  const int32_t* cu_k_ptr = cu_seqlens_k.data_ptr<int32_t>();
  TORCH_CHECK(num_heads_kv > 0, "flash_attn_varlen_func: num_heads_kv must be positive.");
  TORCH_CHECK(num_heads % num_heads_kv == 0, "flash_attn_varlen_func: num_heads must be divisible by num_heads_kv.");
  const int num_groups = num_heads / num_heads_kv;

  // Adaptive L1/L2 tiling: keep per-thread s_i + v_prime well inside L1D/L2
  // while exposing enough (batch * num_heads * MB) tasks to saturate all cores.
#define LAUNCH_FLASH_ATTN_KERNEL(BLOCK_M, BLOCK_N)                                                                     \
  do {                                                                                                                 \
    int total_q_blocks = 0;                                                                                            \
    int total_kv_blocks = 0;                                                                                           \
    int64_t total_kv_padded_tokens = 0;                                                                                \
    if (is_varlen) {                                                                                                   \
      for (int bs = 0; bs < num_seqs; ++bs) {                                                                          \
        const int32_t sq = cu_q_ptr[bs + 1] - cu_q_ptr[bs];                                                            \
        const int32_t sk = cu_k_ptr[bs + 1] - cu_k_ptr[bs];                                                            \
        TORCH_CHECK(sq <= max_seqlen_q && sk <= max_seqlen_k);                                                         \
        total_q_blocks += div_up(sq, BLOCK_M);                                                                         \
        total_kv_blocks += div_up(sk, BLOCK_N);                                                                        \
        total_kv_padded_tokens += (static_cast<int64_t>(sk) + 15) & ~int64_t(15);                                      \
      }                                                                                                                \
    } else {                                                                                                           \
      total_q_blocks = num_seqs * div_up<int>(max_seqlen_q, BLOCK_M);                                                  \
      total_kv_blocks = num_seqs * div_up<int>(max_seqlen_k, BLOCK_N);                                                 \
      total_kv_padded_tokens = static_cast<int64_t>(num_seqs) * ((max_seqlen_k + 15) & ~int64_t(15));                  \
    }                                                                                                                  \
                                                                                                                       \
    /* Cost model for global K/V prepacking: effective_reuse = Q-block x GQA-group visits per KV block. */             \
    const int padded_head_size = (head_size + 15) & ~15;                                                               \
    const int padded_head_size_v = (head_size_v + 15) & ~15;                                                           \
    const bool pad_d = (head_size != padded_head_size);                                                                \
    const int total_q_tasks = total_q_blocks * num_heads;                                                              \
    const int kv_blocks_per_seq = (!is_varlen && max_seqlen_k > 512) ? div_up<int>(max_seqlen_k, BLOCK_N) : 0;         \
    const int auto_num_splits = (!is_varlen && max_seqlen_k > 512 && total_q_tasks > 0 && total_q_tasks < num_threads) \
                                    ? std::min({num_threads / total_q_tasks, kv_blocks_per_seq, num_threads})          \
                                    : 1;                                                                               \
    if (auto_num_splits >= 2) {                                                                                        \
      const size_t k_pe = static_cast<size_t>(num_heads_kv) * total_kv_padded_tokens * padded_head_size;               \
      const size_t v_pe = static_cast<size_t>(num_heads_kv) * total_kv_padded_tokens * padded_head_size_v;             \
      const size_t prepack_sz = (k_pe + v_pe) * sizeof(uint16_t);                                                      \
      if (prepack_sz <= kMaxPrepackBytes) {                                                                            \
        const size_t sz =                                                                                              \
            per_thread_buffer_bytes<BLOCK_M, BLOCK_N>(padded_head_size, padded_head_size_v, pad_d, true);              \
        const int64_t num_rows_splits = static_cast<int64_t>(num_seqs) * num_heads * max_seqlen_q * auto_num_splits;   \
        cpu::Workspace ws;                                                                                             \
        const size_t off_buf = ws.reserve_bytes(static_cast<size_t>(num_threads) * sz);                                \
        const size_t off_kp = ws.reserve_bytes(k_pe * sizeof(uint16_t));                                               \
        const size_t off_vp = ws.reserve_bytes(v_pe * sizeof(uint16_t));                                               \
        const size_t off_po = ws.reserve<float>(num_rows_splits * padded_head_size_v);                                 \
        const size_t off_pm = ws.reserve<float>(num_rows_splits);                                                      \
        const size_t off_pl = ws.reserve<float>(num_rows_splits);                                                      \
        ws.allocate();                                                                                                 \
        AT_DISPATCH_REDUCED_FLOATING_TYPES(q.scalar_type(), "flash_attn_varlen_func_split_kv", [&] {                   \
          flash_attn_split_kv_impl<scalar_t, BLOCK_M, BLOCK_N>(                                                        \
              out.data_ptr<scalar_t>(),                                                                                \
              q.data_ptr<scalar_t>(),                                                                                  \
              k.data_ptr<scalar_t>(),                                                                                  \
              v.data_ptr<scalar_t>(),                                                                                  \
              ws.ptr<void>(off_buf),                                                                                   \
              ws.ptr<scalar_t>(off_kp),                                                                                \
              ws.ptr<scalar_t>(off_vp),                                                                                \
              ws.ptr<float>(off_po),                                                                                   \
              ws.ptr<float>(off_pm),                                                                                   \
              ws.ptr<float>(off_pl),                                                                                   \
              static_cast<int>(max_seqlen_q),                                                                          \
              static_cast<int>(max_seqlen_k),                                                                          \
              num_seqs,                                                                                                \
              num_heads,                                                                                               \
              num_heads_kv,                                                                                            \
              head_size,                                                                                               \
              head_size_v,                                                                                             \
              q_strideM,                                                                                               \
              q_strideH,                                                                                               \
              k_strideN,                                                                                               \
              k_strideH,                                                                                               \
              v_strideN,                                                                                               \
              v_strideH,                                                                                               \
              o_strideM,                                                                                               \
              o_strideH,                                                                                               \
              _sm_scale,                                                                                               \
              sz,                                                                                                      \
              auto_num_splits,                                                                                         \
              causal);                                                                                                 \
        });                                                                                                            \
        break;                                                                                                         \
      }                                                                                                                \
    }                                                                                                                  \
                                                                                                                       \
    const double avg_mb = static_cast<double>(total_q_blocks) / std::max(num_seqs, 1);                                 \
    const double effective_reuse = causal ? 0.5 * (avg_mb + 1.0) * num_groups : avg_mb * num_groups;                   \
    const size_t k_packed_elems = static_cast<size_t>(num_heads_kv) * total_kv_padded_tokens * padded_head_size;       \
    const size_t v_packed_elems = static_cast<size_t>(num_heads_kv) * total_kv_padded_tokens * padded_head_size_v;     \
    const size_t prepack_bytes = (k_packed_elems + v_packed_elems) * sizeof(uint16_t);                                 \
    const bool use_prepack = (effective_reuse >= 2.0) && (max_seqlen_k > 64) && (prepack_bytes <= kMaxPrepackBytes);   \
                                                                                                                       \
    const bool alloc_q_buf = pad_d || (q_strideM > padded_head_size);                                                  \
    const size_t sz =                                                                                                  \
        per_thread_buffer_bytes<BLOCK_M, BLOCK_N>(padded_head_size, padded_head_size_v, alloc_q_buf, use_prepack);     \
    cpu::Workspace ws;                                                                                                 \
    /* 1. M-invariant per-thread scratch first (64B aligned, NUMA first-touch) */                                      \
    const size_t off_buf = ws.reserve_bytes(static_cast<size_t>(num_threads) * sz);                                    \
    /* 2. M-dependent metadata & prepacked K/V buffers second */                                                       \
    size_t off_q_idx = 0;                                                                                              \
    size_t off_q_cost = 0;                                                                                             \
    size_t off_kv_idx = 0;                                                                                             \
    size_t off_kv_off = 0;                                                                                             \
    size_t off_kp = 0;                                                                                                 \
    size_t off_vp = 0;                                                                                                 \
    if (is_varlen) {                                                                                                   \
      off_q_idx = ws.reserve<int32_t>(static_cast<int64_t>(total_q_blocks) * 2);                                       \
      off_q_cost = ws.reserve<int64_t>(static_cast<int64_t>(total_q_blocks) + 1);                                      \
      if (use_prepack) {                                                                                               \
        off_kv_idx = ws.reserve<int32_t>(static_cast<int64_t>(total_kv_blocks) * 2);                                   \
        off_kv_off = ws.reserve<int64_t>(num_seqs);                                                                    \
      }                                                                                                                \
    }                                                                                                                  \
    if (use_prepack) {                                                                                                 \
      off_kp = ws.reserve_bytes(k_packed_elems * sizeof(uint16_t));                                                    \
      off_vp = ws.reserve_bytes(v_packed_elems * sizeof(uint16_t));                                                    \
    }                                                                                                                  \
    ws.allocate();                                                                                                     \
                                                                                                                       \
    void* buffer_ptr = ws.ptr<void>(off_buf);                                                                          \
    int32_t* q_indices_ptr = is_varlen ? ws.ptr<int32_t>(off_q_idx) : nullptr;                                         \
    int64_t* q_prefix_cost_ptr = is_varlen ? ws.ptr<int64_t>(off_q_cost) : nullptr;                                    \
    int32_t* kv_indices_ptr = (is_varlen && use_prepack) ? ws.ptr<int32_t>(off_kv_idx) : nullptr;                      \
    int64_t* kv_seq_offsets_ptr = (is_varlen && use_prepack) ? ws.ptr<int64_t>(off_kv_off) : nullptr;                  \
                                                                                                                       \
    if (is_varlen) {                                                                                                   \
      int q_idx = 0;                                                                                                   \
      int kv_idx = 0;                                                                                                  \
      int64_t kv_off = 0;                                                                                              \
      q_prefix_cost_ptr[0] = 0;                                                                                        \
      for (int32_t bs = 0; bs < num_seqs; ++bs) {                                                                      \
        const int32_t sq = cu_q_ptr[bs + 1] - cu_q_ptr[bs];                                                            \
        const int32_t sk = cu_k_ptr[bs + 1] - cu_k_ptr[bs];                                                            \
        const int32_t q_blocks = div_up(sq, BLOCK_M);                                                                  \
        const int32_t causal_off = sk - sq;                                                                            \
        for (int32_t off = 0; off < q_blocks; ++off) {                                                                 \
          const int32_t mb_off = causal ? ((off & 1) ? (q_blocks - 1 - (off >> 1)) : (off >> 1)) : off;                \
          const int32_t m_start = mb_off * BLOCK_M;                                                                    \
          const int32_t m_len = std::min<int32_t>(BLOCK_M, sq - m_start);                                              \
          const int32_t n_keys =                                                                                       \
              causal ? std::max<int32_t>(0, std::min<int32_t>(m_start + m_len + causal_off, sk)) : sk;                 \
          q_indices_ptr[q_idx * 2 + 0] = bs;                                                                           \
          q_indices_ptr[q_idx * 2 + 1] = mb_off;                                                                       \
          q_prefix_cost_ptr[q_idx + 1] =                                                                               \
              q_prefix_cost_ptr[q_idx] + static_cast<int64_t>(m_len) * std::max(n_keys, 16);                           \
          ++q_idx;                                                                                                     \
        }                                                                                                              \
        if (use_prepack) {                                                                                             \
          const int32_t kv_blocks = div_up(sk, BLOCK_N);                                                               \
          kv_seq_offsets_ptr[bs] = kv_off;                                                                             \
          kv_off += (static_cast<int64_t>(sk) + 15) & ~int64_t(15);                                                    \
          for (int32_t off = 0; off < kv_blocks; ++off) {                                                              \
            kv_indices_ptr[kv_idx * 2 + 0] = bs;                                                                       \
            kv_indices_ptr[kv_idx * 2 + 1] = off;                                                                      \
            ++kv_idx;                                                                                                  \
          }                                                                                                            \
        }                                                                                                              \
      }                                                                                                                \
    }                                                                                                                  \
                                                                                                                       \
    AT_DISPATCH_REDUCED_FLOATING_TYPES(q.scalar_type(), "flash_attn_varlen_func", [&] {                                \
      scalar_t* kp_ptr = use_prepack ? ws.ptr<scalar_t>(off_kp) : nullptr;                                             \
      scalar_t* vp_ptr = use_prepack ? ws.ptr<scalar_t>(off_vp) : nullptr;                                             \
      AT_DISPATCH_BOOL2(is_varlen, IS_VARLEN, use_prepack, USE_PREPACK, [&] {                                          \
        flash_attn_kernel_impl<scalar_t, BLOCK_M, BLOCK_N, IS_VARLEN, USE_PREPACK>(                                    \
            out.data_ptr<scalar_t>(),                                                                                  \
            q.data_ptr<scalar_t>(),                                                                                    \
            k.data_ptr<scalar_t>(),                                                                                    \
            v.data_ptr<scalar_t>(),                                                                                    \
            cu_q_ptr,                                                                                                  \
            cu_k_ptr,                                                                                                  \
            buffer_ptr,                                                                                                \
            q_indices_ptr,                                                                                             \
            q_prefix_cost_ptr,                                                                                         \
            kv_indices_ptr,                                                                                            \
            kv_seq_offsets_ptr,                                                                                        \
            kp_ptr,                                                                                                    \
            vp_ptr,                                                                                                    \
            total_q_blocks,                                                                                            \
            total_kv_blocks,                                                                                           \
            total_kv_padded_tokens,                                                                                    \
            static_cast<int>(max_seqlen_q),                                                                            \
            static_cast<int>(max_seqlen_k),                                                                            \
            num_seqs,                                                                                                  \
            num_heads,                                                                                                 \
            num_heads_kv,                                                                                              \
            head_size,                                                                                                 \
            head_size_v,                                                                                               \
            q_strideM,                                                                                                 \
            q_strideH,                                                                                                 \
            k_strideN,                                                                                                 \
            k_strideH,                                                                                                 \
            v_strideN,                                                                                                 \
            v_strideH,                                                                                                 \
            o_strideM,                                                                                                 \
            o_strideH,                                                                                                 \
            _sm_scale,                                                                                                 \
            sz,                                                                                                        \
            causal);                                                                                                   \
      });                                                                                                              \
    });                                                                                                                \
  } while (0)

  if (max_seqlen_q <= 64) {
    LAUNCH_FLASH_ATTN_KERNEL(32, 64);
  } else if (
      max_seqlen_q <= 512 ||
      static_cast<int64_t>(num_seqs) * num_heads * div_up<int64_t>(max_seqlen_q, 128) < 4 * num_threads) {
    LAUNCH_FLASH_ATTN_KERNEL(64, 512);
  } else if (max_seqlen_k >= 4096) {
    LAUNCH_FLASH_ATTN_KERNEL(128, 1024);
  } else {
    LAUNCH_FLASH_ATTN_KERNEL(128, 512);
  }

#undef LAUNCH_FLASH_ATTN_KERNEL

  return out;
}
