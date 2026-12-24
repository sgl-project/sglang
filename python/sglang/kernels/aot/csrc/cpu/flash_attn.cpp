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
//  * Tri Dao FA2/FA3 compatible signature with entry checks for unsupported options.
//  * Bottom-right causal mask alignment matching FA2/FA3 (all-masked rows emit 0).
//  * Adaptive L1/L2 tiling: (BLOCK_M, BLOCK_N) chosen from {(32, 64), (64, 512), (128, 512)}.
//  * Uses cpu::Workspace (64B-aligned, 2 MB hugepage-backed) for thread-local scratch
//    and prepacked K/V buffers.
//  * Cost-model-driven global K/V VNNI-2 prepacking + GQA KV-head grouping:
//    - Prepack K ([Hkv, total_k, D] per-block VNNI-2 with ld=kv_block_len) and
//      V ([Hkv, total_v_padded, Dv] with minimal even-row padding) once in parallel
//      when effective KV reuse >= 2 and memory footprint <= 256 MB.
//    - Compute loops order (bs, head_kv_id, group_id, mb) / (head_kv_id, group_id, q_blk)
//      so each core reuses the same KV head in L2 across Q blocks and GQA groups.
//    - Fallback on-the-fly path packs K/V into per-thread Btmp with minimal even-K pad.

namespace {

constexpr size_t kMaxPrepackBytes = 256ULL * 1024 * 1024;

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
    float sm_scale,
    size_t buffer_size_per_thread,
    bool causal) {
  const int o_strideM = num_heads * head_size_v;
  const int o_strideH = head_size_v;
  const int ldb_tmp = std::max(head_size, head_size_v);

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
            k_packed + (static_cast<int64_t>(head_kv_id) * total_kv_padded_tokens + kv_seq_off + n) * head_size;
        pack_vnni<scalar_t>(
            /*    dst */ k_dst,
            /*    src */ k + (seq_k_start_loc + n) * k_strideN + head_kv_id * k_strideH,
            /*     N  */ kv_block_len,
            /*     K  */ head_size,
            /* ld_src */ k_strideN,
            /* ld_dst */ k_ldb);

        scalar_t* __restrict__ v_dst =
            v_packed + (static_cast<int64_t>(head_kv_id) * total_kv_padded_tokens + kv_seq_off + n) * head_size_v;
        pack_vnni2<scalar_t>(
            /*    dst */ v_dst,
            /*    src */ v + (seq_k_start_loc + n) * v_strideN + head_kv_id * v_strideH,
            /*     K  */ kv_block_len,
            /*     N  */ head_size_v,
            /* ld_src */ v_strideN,
            /* ld_dst */ head_size_v);
        // Zero-pad tail V rows to multiple of 16 (matching k_ldb) so P @ V BRGEMM K stays 16-aligned.
        if (kv_block_len < k_ldb) {
          const int64_t packed_rows = (kv_block_len + 1) >> 1;
          const int64_t target_rows = k_ldb >> 1;
          if (packed_rows < target_rows) {
            fill_stub(v_dst + packed_rows * head_size_v * 2, 0.f, (target_rows - packed_rows) * head_size_v * 2);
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

  parallel_for(total_tasks, [&](int begin, int end) {
    int bs{0}, head_kv_id{0}, group_id{0}, mb{0};
    if constexpr (IS_VARLEN) {
      data_index_init(begin, head_kv_id, num_heads_kv, group_id, num_groups, mb, total_q_blocks);
    } else {
      data_index_init(begin, bs, batches, head_kv_id, num_heads_kv, group_id, num_groups, mb, mb_per_seq);
    }

    int tid = get_thread_num();
    // Separate s_i (FP32) and s_delta (scalar_t) to avoid store-forwarding stalls during softmax.
    float* __restrict__ s_i = reinterpret_cast<float*>(static_cast<char*>(buffer) + tid * buffer_size_per_thread);

    // v_prime: [BLOCK_M, head_size_v]
    float* __restrict__ v_prime = s_i + BLOCK_M * BLOCK_N;

    // s_delta: [BLOCK_M, BLOCK_N]
    scalar_t* __restrict__ s_delta = reinterpret_cast<scalar_t*>(v_prime + BLOCK_M * head_size_v);

    // Btmp: [BLOCK_N, max(head_size, head_size_v)] (only needed when !USE_PREPACK)
    scalar_t* __restrict__ Btmp = USE_PREPACK ? nullptr : (s_delta + BLOCK_M * BLOCK_N);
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
        m = mb * BLOCK_M;
        kv_seq_off = USE_PREPACK ? static_cast<int64_t>(bs) * fixed_kv_padded_seqlen : 0;
      }

      const int m_size = std::min(BLOCK_M, seqlen_q - m);
      assert(m_size > 0);

      const scalar_t* __restrict__ q_ptr = q + (seq_q_start_loc + m) * q_strideM + head_id * q_strideH;

      fill_stub(v_prime, 0.f, m_size * head_size_v);
      fill_stub(s_prime, 0.f, m_size);
      fill_stub(m_prime, -std::numeric_limits<scalar_t>::infinity(), m_size);

      // Tri Dao FA2/FA3 bottom-right causal alignment: query row attends to k <= row + (seqlen_k - seqlen_q).
      const int causal_offset = seqlen_k - seqlen_q;
      const int num_keys = causal ? std::min(m + m_size + causal_offset, seqlen_k) : seqlen_k;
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
          k_blk_ptr =
              k_packed + (static_cast<int64_t>(head_kv_id) * total_kv_padded_tokens + kv_seq_off + n) * head_size;
        } else {
          k_ldb = padded_n_size;
          pack_vnni<scalar_t>(
              /*    dst */ Btmp,
              /*    src */ k + (seq_k_start_loc + n) * k_strideN + head_kv_id * k_strideH,
              /*     N  */ n_size,
              /*     K  */ head_size,
              /* ld_src */ k_strideN,
              /* ld_dst */ k_ldb);
          k_blk_ptr = Btmp;
        }

        // calculate s_i <- Q @ K
        at::native::cpublas::brgemm(
            /* M     */ m_size,
            /* N     */ padded_n_size,
            /* K     */ head_size,
            /* lda   */ q_strideM,
            /* ldb   */ k_ldb,
            /* ldc   */ BLOCK_N,
            /* add_C */ false,
            /* A     */ q_ptr,
            /* B     */ k_blk_ptr,
            /* C     */ s_i);

        // apply bottom-right causal mask
        if (causal && n + n_size - 1 > m + causal_offset) {
          for (int row = 0; row < m_size; ++row) {
            int last_col = m + row + causal_offset - n;
            last_col = std::max(last_col, -1);
            if (last_col + 1 < n_size) {
              float* row_ptr = s_i + row * BLOCK_N;
              fill_stub(row_ptr + last_col + 1, -std::numeric_limits<float>::infinity(), n_size - last_col - 1);
            }
          }
        }

        const bool is_first = (n == 0);
        for (int row = 0; row < m_size; ++row) {
          flash_attn_softmax<scalar_t, BLOCK_M, BLOCK_N>::apply(
              s_i,
              s_delta,
              v_prime,
              s_prime,
              m_prime,
              m_size,
              n_size,
              padded_n_size,
              head_size_v,
              sm_scale,
              row,
              is_first);
        }

        const scalar_t* __restrict__ v_blk_ptr;
        if constexpr (USE_PREPACK) {
          v_blk_ptr =
              v_packed + (static_cast<int64_t>(head_kv_id) * total_kv_padded_tokens + kv_seq_off + n) * head_size_v;
        } else {
          pack_vnni2<scalar_t>(
              /*    dst */ Btmp,
              /*    src */ v + (seq_k_start_loc + n) * v_strideN + head_kv_id * v_strideH,
              /*     K  */ n_size,
              /*     N  */ head_size_v,
              /* ld_src */ v_strideN,
              /* ld_dst */ head_size_v);
          v_blk_ptr = Btmp;
        }

        // calculate V' <- s_delta @ V + V'
        at::native::cpublas::brgemm(
            /* M     */ m_size,
            /* N     */ head_size_v,
            /* K     */ padded_n_size,
            /* lda   */ BLOCK_N,
            /* ldb   */ head_size_v,
            /* ldc   */ head_size_v,
            /* add_C */ n > 0,
            /* A     */ s_delta,
            /* B     */ v_blk_ptr,
            /* C     */ v_prime);
      }  // loop with seqlen_k

      scalar_t* __restrict__ out_ptr = out + (seq_q_start_loc + m) * o_strideM + head_id * o_strideH;
      for (int row = 0; row < m_size; ++row) {
        float s = s_prime[row] > 0.f ? 1.f / s_prime[row] : 0.f;
        copy_stub<scalar_t>(out_ptr + row * o_strideM, v_prime + row * head_size_v, s, head_size_v);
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
inline size_t per_thread_buffer_bytes(int head_size, int head_size_v, bool use_prepack) {
  static_assert(BLOCK_M <= BLOCK_N, "Make sure BLOCK_M <= BLOCK_N to prevent buffer overflows during causal masking");
  const size_t btmp_bytes =
      use_prepack ? 0 : static_cast<size_t>(BLOCK_N) * std::max(head_size, head_size_v) * sizeof(uint16_t);
  const size_t raw_bytes =
      /* s_i     */ static_cast<size_t>(BLOCK_M) * BLOCK_N * sizeof(float) +
      /* v_prime */ static_cast<size_t>(BLOCK_M) * head_size_v * sizeof(float) +
      /* s_delta */ static_cast<size_t>(BLOCK_M) * BLOCK_N * sizeof(uint16_t) +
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
    CHECK_INPUT(out);
    CHECK_DIM(3, out);
    CHECK_EQ(out.size(0), num_tokens);
    CHECK_EQ(out.size(1), num_heads);
    CHECK_EQ(out.size(2), head_size_v);
    CHECK_EQ(out.scalar_type(), q.scalar_type());
  } else {
    out = at::empty({num_tokens, num_heads, head_size_v}, q.options());
  }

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
  const int num_groups = num_heads / num_heads_kv;
  TORCH_CHECK(num_groups * num_heads_kv == num_heads);

  // Adaptive L1/L2 tiling: keep per-thread s_i + v_prime well inside L1D/L2
  // while exposing enough (batch * num_heads * MB) tasks to saturate all cores.
#define LAUNCH_FLASH_ATTN_KERNEL(BLOCK_M, BLOCK_N)                                                                   \
  do {                                                                                                               \
    int total_q_blocks = 0;                                                                                          \
    int total_kv_blocks = 0;                                                                                         \
    int64_t total_kv_padded_tokens = 0;                                                                              \
    if (is_varlen) {                                                                                                 \
      for (int bs = 0; bs < num_seqs; ++bs) {                                                                        \
        const int32_t sq = cu_q_ptr[bs + 1] - cu_q_ptr[bs];                                                          \
        const int32_t sk = cu_k_ptr[bs + 1] - cu_k_ptr[bs];                                                          \
        TORCH_CHECK(sq <= max_seqlen_q && sk <= max_seqlen_k);                                                       \
        total_q_blocks += div_up(sq, BLOCK_M);                                                                       \
        total_kv_blocks += div_up(sk, BLOCK_N);                                                                      \
        total_kv_padded_tokens += (static_cast<int64_t>(sk) + 15) & ~int64_t(15);                                    \
      }                                                                                                              \
    } else {                                                                                                         \
      total_q_blocks = num_seqs * div_up<int>(max_seqlen_q, BLOCK_M);                                                \
      total_kv_blocks = num_seqs * div_up<int>(max_seqlen_k, BLOCK_N);                                               \
      total_kv_padded_tokens = static_cast<int64_t>(num_seqs) * ((max_seqlen_k + 15) & ~int64_t(15));                \
    }                                                                                                                \
                                                                                                                     \
    /* Cost model for global K/V prepacking: effective_reuse = Q-block x GQA-group visits per KV block. */           \
    const double avg_mb = static_cast<double>(total_q_blocks) / std::max(num_seqs, 1);                               \
    const double effective_reuse = causal ? 0.5 * (avg_mb + 1.0) * num_groups : avg_mb * num_groups;                 \
    const size_t k_packed_elems = static_cast<size_t>(num_heads_kv) * total_kv_padded_tokens * head_size;            \
    const size_t v_packed_elems = static_cast<size_t>(num_heads_kv) * total_kv_padded_tokens * head_size_v;          \
    const size_t prepack_bytes = (k_packed_elems + v_packed_elems) * sizeof(uint16_t);                               \
    const bool use_prepack = (effective_reuse >= 2.0) && (max_seqlen_k > 64) && (prepack_bytes <= kMaxPrepackBytes); \
                                                                                                                     \
    const size_t sz = per_thread_buffer_bytes<BLOCK_M, BLOCK_N>(head_size, head_size_v, use_prepack);                \
    cpu::Workspace ws;                                                                                               \
    /* 1. M-invariant per-thread scratch first (64B aligned, NUMA first-touch) */                                    \
    const size_t off_buf = ws.reserve_bytes(static_cast<size_t>(num_threads) * sz);                                  \
    /* 2. M-dependent metadata & prepacked K/V buffers second */                                                     \
    size_t off_q_idx = 0;                                                                                            \
    size_t off_kv_idx = 0;                                                                                           \
    size_t off_kv_off = 0;                                                                                           \
    size_t off_kp = 0;                                                                                               \
    size_t off_vp = 0;                                                                                               \
    if (is_varlen) {                                                                                                 \
      off_q_idx = ws.reserve<int32_t>(static_cast<int64_t>(total_q_blocks) * 2);                                     \
      if (use_prepack) {                                                                                             \
        off_kv_idx = ws.reserve<int32_t>(static_cast<int64_t>(total_kv_blocks) * 2);                                 \
        off_kv_off = ws.reserve<int64_t>(num_seqs);                                                                  \
      }                                                                                                              \
    }                                                                                                                \
    if (use_prepack) {                                                                                               \
      off_kp = ws.reserve_bytes(k_packed_elems * sizeof(uint16_t));                                                  \
      off_vp = ws.reserve_bytes(v_packed_elems * sizeof(uint16_t));                                                  \
    }                                                                                                                \
    ws.allocate();                                                                                                   \
                                                                                                                     \
    void* buffer_ptr = ws.ptr<void>(off_buf);                                                                        \
    int32_t* q_indices_ptr = is_varlen ? ws.ptr<int32_t>(off_q_idx) : nullptr;                                       \
    int32_t* kv_indices_ptr = (is_varlen && use_prepack) ? ws.ptr<int32_t>(off_kv_idx) : nullptr;                    \
    int64_t* kv_seq_offsets_ptr = (is_varlen && use_prepack) ? ws.ptr<int64_t>(off_kv_off) : nullptr;                \
                                                                                                                     \
    if (is_varlen) {                                                                                                 \
      int q_idx = 0;                                                                                                 \
      int kv_idx = 0;                                                                                                \
      int64_t kv_off = 0;                                                                                            \
      for (int32_t bs = 0; bs < num_seqs; ++bs) {                                                                    \
        const int32_t sq = cu_q_ptr[bs + 1] - cu_q_ptr[bs];                                                          \
        const int32_t q_blocks = div_up(sq, BLOCK_M);                                                                \
        for (int32_t off = 0; off < q_blocks; ++off) {                                                               \
          q_indices_ptr[q_idx * 2 + 0] = bs;                                                                         \
          q_indices_ptr[q_idx * 2 + 1] = off;                                                                        \
          ++q_idx;                                                                                                   \
        }                                                                                                            \
        if (use_prepack) {                                                                                           \
          const int32_t sk = cu_k_ptr[bs + 1] - cu_k_ptr[bs];                                                        \
          const int32_t kv_blocks = div_up(sk, BLOCK_N);                                                             \
          kv_seq_offsets_ptr[bs] = kv_off;                                                                           \
          kv_off += (static_cast<int64_t>(sk) + 15) & ~int64_t(15);                                                  \
          for (int32_t off = 0; off < kv_blocks; ++off) {                                                            \
            kv_indices_ptr[kv_idx * 2 + 0] = bs;                                                                     \
            kv_indices_ptr[kv_idx * 2 + 1] = off;                                                                    \
            ++kv_idx;                                                                                                \
          }                                                                                                          \
        }                                                                                                            \
      }                                                                                                              \
    }                                                                                                                \
                                                                                                                     \
    AT_DISPATCH_REDUCED_FLOATING_TYPES(q.scalar_type(), "flash_attn_varlen_func", [&] {                              \
      scalar_t* kp_ptr = use_prepack ? ws.ptr<scalar_t>(off_kp) : nullptr;                                           \
      scalar_t* vp_ptr = use_prepack ? ws.ptr<scalar_t>(off_vp) : nullptr;                                           \
      AT_DISPATCH_BOOL2(is_varlen, IS_VARLEN, use_prepack, USE_PREPACK, [&] {                                        \
        flash_attn_kernel_impl<scalar_t, BLOCK_M, BLOCK_N, IS_VARLEN, USE_PREPACK>(                                  \
            out.data_ptr<scalar_t>(),                                                                                \
            q.data_ptr<scalar_t>(),                                                                                  \
            k.data_ptr<scalar_t>(),                                                                                  \
            v.data_ptr<scalar_t>(),                                                                                  \
            cu_q_ptr,                                                                                                \
            cu_k_ptr,                                                                                                \
            buffer_ptr,                                                                                              \
            q_indices_ptr,                                                                                           \
            kv_indices_ptr,                                                                                          \
            kv_seq_offsets_ptr,                                                                                      \
            kp_ptr,                                                                                                  \
            vp_ptr,                                                                                                  \
            total_q_blocks,                                                                                          \
            total_kv_blocks,                                                                                         \
            total_kv_padded_tokens,                                                                                  \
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
            _sm_scale,                                                                                               \
            sz,                                                                                                      \
            causal);                                                                                                 \
      });                                                                                                            \
    });                                                                                                              \
  } while (0)

  if (max_seqlen_q <= 64) {
    LAUNCH_FLASH_ATTN_KERNEL(32, 64);
  } else if (
      max_seqlen_q <= 512 ||
      static_cast<int64_t>(num_seqs) * num_heads * div_up<int64_t>(max_seqlen_q, 128) < 2 * num_threads) {
    LAUNCH_FLASH_ATTN_KERNEL(64, 512);
  } else {
    LAUNCH_FLASH_ATTN_KERNEL(128, 512);
  }

#undef LAUNCH_FLASH_ATTN_KERNEL

  return out;
}
