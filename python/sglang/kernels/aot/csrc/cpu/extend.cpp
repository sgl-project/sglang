#include "common.h"
#include "flash_attn.h"
#include "gemm.h"
#include "workspace.h"

/*
 * NOTE: CPU AMX Extend Attention (`extend_attention_cpu`)
 *
 *  * Adaptive L1/L2 tiling: prepack path selects (32, 256) / (64, 512) / (128, 512) / (64, 1024) / (128, 1024)
 *    by max_len_extend, concurrency, and max_seq_len_kv; non-prepack path uses (32, 64) / (64, 256) / (128, 256).
 *
 *  * cpu::Workspace (64B-aligned, 2 MB hugepage): reserves M-invariant per-thread scratch first, then metadata
 *    and prepacked K/V buffers.
 *
 *  * Cost-model global K/V VNNI-2 prepack: enabled for non-cross-attn, non-tree-mask calls with
 *    max_seq_len_kv > 64, effective_reuse >= 2.0, and footprint <= 256 MB. Unifies prefix (k_buffer/v_buffer)
 *    and extend (k_extend/v_extend) into contiguous 16-aligned blocks via 64-token sub-chunks (saturating cores
 *    even when H_KV == 1), then orders Phase 2 by (head_kv_id, group_id, q_blk) for GQA L2 KV reuse.
 *
 *  * Load-balanced scheduling & fast masking: causal zigzag pairing + FLOP-weighted prefix-sum partitioning
 *    (`parallel_for_cost`), SWA left-boundary block skipping, and per-row `valid_n`/`is_first` softmax pruning.
 *    (Strided Q is read directly by BRGEMM; per-thread q_buf copy is omitted because small-tile stores stall AMX.)
 */

namespace {

// NOTE: `tree_mask` is a flat [batches * qlen * qlen] bool tensor (TreeMaskMode::QLEN_ONLY, qlen == max_len_extend)
// where row i = query draft token, col j = key draft token; prefix tokens are implicitly visible.
constexpr size_t kMaxExtendPrepackBytes = 256ULL * 1024 * 1024;
constexpr int kPrepackSubChunk = 64;

// Pack K tokens in [chunk_start, chunk_start + chunk_len) into VNNI-2 dst (straddling prefix/extend if needed).
template <typename scalar_t, typename packed_t, typename index_t>
inline void pack_k_range(
    scalar_t* __restrict__ dst,
    const packed_t* __restrict__ k_buffer,
    const float* __restrict__ k_buf_scale,
    const scalar_t* __restrict__ k_extend,
    const index_t* __restrict__ req_to_token_row,
    int head_kv_id,
    int chunk_start,
    int chunk_len,
    int p_end,
    int seq_len_prefix,
    int seq_extend_start_loc,
    int kv_offset,
    int head_size,
    int k_strideN,
    int k_strideH,
    int ke_strideN,
    int ke_strideH,
    int ld_dst) {
  const int p_len = std::min(chunk_len, std::max(0, p_end - chunk_start));
  const int e_len = chunk_len - p_len;
  if (p_len > 0) {
    pack_vnni<scalar_t, packed_t, index_t>(
        /*       dst */ dst,
        /*       src */ k_buffer + head_kv_id * k_strideH,
        /* src_scale */ k_buf_scale,
        /*       ind */ req_to_token_row + chunk_start + kv_offset,
        /*         N */ p_len,
        /*         K */ head_size,
        /*    ld_src */ k_strideN,
        /*    ld_dst */ ld_dst);
  }
  if (e_len > 0) {
    const int e_start = (chunk_start + p_len) - seq_len_prefix;
    pack_vnni<scalar_t>(
        /*    dst */ dst + p_len * 2,
        /*    src */ k_extend + (seq_extend_start_loc + e_start) * ke_strideN + head_kv_id * ke_strideH,
        /*      N */ e_len,
        /*      K */ head_size,
        /* ld_src */ ke_strideN,
        /* ld_dst */ ld_dst);
  }
}

// Pack V tokens in [chunk_start, chunk_start + chunk_len) into VNNI-2 dst (straddling prefix/extend if needed).
template <typename scalar_t, typename packed_t, typename index_t>
inline void pack_v_range(
    scalar_t* __restrict__ dst,
    const packed_t* __restrict__ v_buffer,
    const float* __restrict__ v_buf_scale,
    const scalar_t* __restrict__ v_extend,
    const index_t* __restrict__ req_to_token_row,
    int head_kv_id,
    int chunk_start,
    int chunk_len,
    int p_end,
    int seq_len_prefix,
    int seq_extend_start_loc,
    int kv_offset,
    int head_size_v,
    int v_strideN,
    int v_strideH,
    int ve_strideN,
    int ve_strideH) {
  const int p_len = std::min(chunk_len, std::max(0, p_end - chunk_start));
  const int e_len = chunk_len - p_len;
  if (e_len == 0) {
    pack_vnni2<scalar_t, packed_t, index_t>(
        /*       dst */ dst,
        /*       src */ v_buffer + head_kv_id * v_strideH,
        /* src_scale */ v_buf_scale,
        /*       ind */ req_to_token_row + chunk_start + kv_offset,
        /*         K */ p_len,
        /*         N */ head_size_v,
        /*    ld_src */ v_strideN,
        /*    ld_dst */ head_size_v);
  } else if (p_len == 0) {
    const int e_start = chunk_start - seq_len_prefix;
    pack_vnni2<scalar_t>(
        /*    dst */ dst,
        /*    src */ v_extend + (seq_extend_start_loc + e_start) * ve_strideN + head_kv_id * ve_strideH,
        /*      K */ e_len,
        /*      N */ head_size_v,
        /* ld_src */ ve_strideN,
        /* ld_dst */ head_size_v);
  } else if ((p_len & 1) == 0) {
    pack_vnni2<scalar_t, packed_t, index_t>(
        /*       dst */ dst,
        /*       src */ v_buffer + head_kv_id * v_strideH,
        /* src_scale */ v_buf_scale,
        /*       ind */ req_to_token_row + chunk_start + kv_offset,
        /*         K */ p_len,
        /*         N */ head_size_v,
        /*    ld_src */ v_strideN,
        /*    ld_dst */ head_size_v);
    pack_vnni2<scalar_t>(
        /*    dst */ dst + (p_len >> 1) * head_size_v * 2,
        /*    src */ v_extend + seq_extend_start_loc * ve_strideN + head_kv_id * ve_strideH,
        /*      K */ e_len,
        /*      N */ head_size_v,
        /* ld_src */ ve_strideN,
        /* ld_dst */ head_size_v);
  } else {
    // Odd p_len straddling seq_len_prefix: pack even prefix rows, pair boundary (prefix[last], extend[0]),
    // then pack remaining extend rows.
    if (p_len > 1) {
      pack_vnni2<scalar_t, packed_t, index_t>(
          /*       dst */ dst,
          /*       src */ v_buffer + head_kv_id * v_strideH,
          /* src_scale */ v_buf_scale,
          /*       ind */ req_to_token_row + chunk_start + kv_offset,
          /*         K */ p_len - 1,
          /*         N */ head_size_v,
          /*    ld_src */ v_strideN,
          /*    ld_dst */ head_size_v);
    }
    scalar_t* __restrict__ pair_dst = dst + ((p_len - 1) >> 1) * head_size_v * 2;
    const int64_t p_tok = req_to_token_row[chunk_start + kv_offset + p_len - 1];
    const packed_t* __restrict__ p_row = v_buffer + p_tok * v_strideN + head_kv_id * v_strideH;
    const scalar_t* __restrict__ e_row = v_extend + seq_extend_start_loc * ve_strideN + head_kv_id * ve_strideH;
    const float v_sc = (v_buf_scale != nullptr) ? v_buf_scale[0] : 1.0f;
    for (int d = 0; d < head_size_v; ++d) {
      if constexpr (std::is_same_v<packed_t, at::Float8_e4m3fn>) {
        pair_dst[d * 2 + 0] = static_cast<scalar_t>(static_cast<float>(p_row[d]) * v_sc);
      } else {
        pair_dst[d * 2 + 0] = static_cast<scalar_t>(p_row[d]);
      }
      pair_dst[d * 2 + 1] = e_row[d];
    }
    if (e_len > 1) {
      pack_vnni2<scalar_t>(
          /*    dst */ dst + ((p_len + 1) >> 1) * head_size_v * 2,
          /*    src */ v_extend + (seq_extend_start_loc + 1) * ve_strideN + head_kv_id * ve_strideH,
          /*      K */ e_len - 1,
          /*      N */ head_size_v,
          /* ld_src */ ve_strideN,
          /* ld_dst */ head_size_v);
    }
  }
}

template <typename scalar_t, typename packed_t, typename index_t, int BLOCK_M, int BLOCK_N, bool USE_PREPACK>
void extend_attention_kernel_impl(
    scalar_t* __restrict__ o_extend,
    const scalar_t* __restrict__ q_extend,
    const scalar_t* __restrict__ k_extend,
    const scalar_t* __restrict__ v_extend,
    const packed_t* __restrict__ k_buffer,
    const packed_t* __restrict__ v_buffer,
    const float* __restrict__ k_buf_scale,
    const float* __restrict__ v_buf_scale,
    const index_t* __restrict__ req_to_token,
    const int64_t* __restrict__ req_pool_indices,
    const int64_t* __restrict__ seq_lens,
    const int64_t* __restrict__ encoder_lens,
    const index_t* __restrict__ extend_seq_lens,
    const index_t* __restrict__ extend_start_loc,
    void* __restrict__ buffer,
    scalar_t* __restrict__ k_packed,
    scalar_t* __restrict__ v_packed,
    const int64_t* __restrict__ kv_seq_offsets,
    const int32_t* __restrict__ kv_chunks,
    const int32_t* __restrict__ q_blocks,
    const int64_t* __restrict__ q_prefix_cost,
    int total_kv_chunks,
    int total_q_blocks,
    int64_t total_kv_padded_tokens,
    const scalar_t* __restrict__ sinks,
    const bool* __restrict__ tree_mask,
    int num_heads,
    int num_heads_kv,
    int head_size,
    int head_size_v,
    int q_strideM,
    int q_strideH,
    int ke_strideN,
    int ke_strideH,
    int ve_strideN,
    int ve_strideH,
    int k_strideN,
    int k_strideH,
    int v_strideN,
    int v_strideH,
    float sm_scale,
    int max_context_len,
    size_t buffer_size_per_thread,
    int64_t sliding_window_size,
    bool is_cross_attn,
    bool is_causal,
    bool kv_from_cache,
    bool has_encoder_lens,
    bool has_sink) {
  const int o_strideM = num_heads * head_size_v;
  const int o_strideH = head_size_v;
  const int ldb_tmp = std::max(head_size, head_size_v);
  const int num_groups = num_heads / num_heads_kv;
  TORCH_CHECK(num_groups * num_heads_kv == num_heads);

  // Phase 1: Parallel single-pass K/V VNNI-2 prepacking across [num_heads_kv, total_kv_chunks].
  // Splitting each BLOCK_N block into 64-token sub-chunks keeps all cores busy even when H_KV == 1.
  if constexpr (USE_PREPACK) {
    at::parallel_for(0, num_heads_kv * total_kv_chunks, 0, [&](int begin, int end) {
      int head_kv_id{0}, c_idx{0};
      data_index_init(begin, head_kv_id, num_heads_kv, c_idx, total_kv_chunks);

      for (int i = begin; i < end; ++i) {
        const int bs = kv_chunks[c_idx * 3 + 0];
        const int nb = kv_chunks[c_idx * 3 + 1];
        const int sub = kv_chunks[c_idx * 3 + 2];

        const int seq_len = static_cast<int>(seq_lens[bs]);
        const int seq_len_extend = static_cast<int>(extend_seq_lens[bs]);
        const int seq_len_prefix = seq_len - seq_len_extend;
        const int seq_extend_start_loc = static_cast<int>(extend_start_loc[bs]);
        const index_t* req_to_token_row = req_to_token + req_pool_indices[bs] * max_context_len;
        const int kv_offset = has_encoder_lens ? static_cast<int>(encoder_lens[bs]) : 0;
        const int64_t kv_seq_off = kv_seq_offsets[bs];

        const int n = nb * BLOCK_N;
        const int kv_block_len = std::min(BLOCK_N, seq_len - n);
        const int k_ldb = (kv_block_len + 15) & ~15;
        const int sub_start = sub * kPrepackSubChunk;
        const int chunk_len = std::min(kPrepackSubChunk, kv_block_len - sub_start);
        const int chunk_start = n + sub_start;
        const int p_end = kv_from_cache ? seq_len : seq_len_prefix;

        scalar_t* __restrict__ k_dst =
            k_packed + (static_cast<int64_t>(head_kv_id) * total_kv_padded_tokens + kv_seq_off + n) * head_size;
        pack_k_range<scalar_t, packed_t, index_t>(
            k_dst + sub_start * 2,
            k_buffer,
            k_buf_scale,
            k_extend,
            req_to_token_row,
            head_kv_id,
            chunk_start,
            chunk_len,
            p_end,
            seq_len_prefix,
            seq_extend_start_loc,
            kv_offset,
            head_size,
            k_strideN,
            k_strideH,
            ke_strideN,
            ke_strideH,
            k_ldb);

        scalar_t* __restrict__ v_dst =
            v_packed + (static_cast<int64_t>(head_kv_id) * total_kv_padded_tokens + kv_seq_off + n) * head_size_v;
        pack_v_range<scalar_t, packed_t, index_t>(
            v_dst + (sub_start >> 1) * head_size_v * 2,
            v_buffer,
            v_buf_scale,
            v_extend,
            req_to_token_row,
            head_kv_id,
            chunk_start,
            chunk_len,
            p_end,
            seq_len_prefix,
            seq_extend_start_loc,
            kv_offset,
            head_size_v,
            v_strideN,
            v_strideH,
            ve_strideN,
            ve_strideH);

        // Zero-pad tail V rows to 16-alignment on the last sub-chunk of the block.
        if (sub_start + chunk_len == kv_block_len && kv_block_len < k_ldb) {
          const int64_t packed_rows = (kv_block_len + 1) >> 1;
          const int64_t target_rows = k_ldb >> 1;
          if (packed_rows < target_rows) {
            fill_stub(v_dst + packed_rows * head_size_v * 2, 0.f, (target_rows - packed_rows) * head_size_v * 2);
          }
        }

        data_index_step(head_kv_id, num_heads_kv, c_idx, total_kv_chunks);
      }
    });
  }

  // Phase 2: Attention compute ordered by (head_kv_id, group_id, q_blk) for GQA L2 KV reuse,
  // partitioned across threads by FLOP prefix sum.
  const int total_tasks = num_heads * total_q_blocks;
  parallel_for_cost(num_heads, total_q_blocks, q_prefix_cost, total_tasks, [&](int begin, int end) {
    int head_kv_id{0}, group_id{0}, q_blk{0};
    data_index_init(begin, head_kv_id, num_heads_kv, group_id, num_groups, q_blk, total_q_blocks);

    const int tid = get_thread_num();
    float* __restrict__ s_i = reinterpret_cast<float*>(static_cast<char*>(buffer) + tid * buffer_size_per_thread);
    float* __restrict__ v_prime = s_i + BLOCK_M * BLOCK_N;
    scalar_t* __restrict__ s_delta = reinterpret_cast<scalar_t*>(v_prime + BLOCK_M * head_size_v);
    scalar_t* __restrict__ Btmp = USE_PREPACK ? nullptr : (s_delta + BLOCK_M * BLOCK_N);
    if constexpr (!USE_PREPACK) {
      fill_stub(Btmp, 0.f, BLOCK_N * ldb_tmp);
    }

    alignas(64) float s_prime[BLOCK_M];
    alignas(64) float m_prime[BLOCK_M];

    for (int i = begin; i < end; ++i) {
      const int head_id = head_kv_id * num_groups + group_id;
      const int bs = q_blocks[q_blk * 2 + 0];
      const int mb = q_blocks[q_blk * 2 + 1];

      const int seq_len = static_cast<int>(seq_lens[bs]);
      const int seq_len_extend = static_cast<int>(extend_seq_lens[bs]);
      const int seq_len_prefix = seq_len - seq_len_extend;
      const int seq_extend_start_loc = static_cast<int>(extend_start_loc[bs]);
      const index_t* req_to_token_row = req_to_token + req_pool_indices[bs] * max_context_len;
      const int kv_offset = (has_encoder_lens && !is_cross_attn) ? static_cast<int>(encoder_lens[bs]) : 0;
      const int64_t kv_seq_off = USE_PREPACK ? kv_seq_offsets[bs] : 0;

      const int m = mb * BLOCK_M;
      const int m_size = std::min(BLOCK_M, seq_len_extend - m);

      const int kv_total = is_cross_attn ? static_cast<int>(encoder_lens[bs]) : seq_len;
      const int kv_end = (!is_cross_attn && is_causal) ? std::min(kv_total, seq_len_prefix + m + m_size) : kv_total;
      const int kv_start =
          (!is_cross_attn && sliding_window_size > 0)
              ? (std::max(0, seq_len_prefix + m - static_cast<int>(sliding_window_size) + 1) / BLOCK_N) * BLOCK_N
              : 0;
      const int p_end = (is_cross_attn || kv_from_cache) ? kv_total : seq_len_prefix;

      const scalar_t* __restrict__ q_ptr = q_extend + (seq_extend_start_loc + m) * q_strideM + head_id * q_strideH;

      fill_stub(v_prime, 0.f, m_size * head_size_v);
      fill_stub(s_prime, 0.f, m_size);
      fill_stub(m_prime, -std::numeric_limits<scalar_t>::infinity(), m_size);

      for (int n = kv_start; n < kv_end; n += BLOCK_N) {
        const int n_size = std::min(BLOCK_N, kv_end - n);
        const int padded_n_size = (n_size + 15) & ~15;

        const scalar_t* __restrict__ k_blk_ptr;
        int k_ldb;
        if constexpr (USE_PREPACK) {
          const int kv_block_len = std::min(BLOCK_N, seq_len - n);
          k_ldb = (kv_block_len + 15) & ~15;
          k_blk_ptr =
              k_packed + (static_cast<int64_t>(head_kv_id) * total_kv_padded_tokens + kv_seq_off + n) * head_size;
        } else {
          k_ldb = padded_n_size;
          pack_k_range<scalar_t, packed_t, index_t>(
              Btmp,
              k_buffer,
              k_buf_scale,
              k_extend,
              req_to_token_row,
              head_kv_id,
              n,
              n_size,
              p_end,
              seq_len_prefix,
              seq_extend_start_loc,
              kv_offset,
              head_size,
              k_strideN,
              k_strideH,
              ke_strideN,
              ke_strideH,
              k_ldb);
          k_blk_ptr = Btmp;
        }

        // s_i <- Q @ K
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

        const bool has_tree_mask_block = (tree_mask != nullptr) && (n + n_size > seq_len_prefix);
        const bool is_causal_block =
            !is_cross_attn && is_causal && (tree_mask == nullptr) && (n + n_size - 1 > seq_len_prefix + m);
        const bool is_swa_block = !is_cross_attn && (sliding_window_size > 0) &&
                                  (seq_len_prefix + m + m_size - static_cast<int>(sliding_window_size) > n);
        const bool is_first = (n == kv_start);

        if (has_tree_mask_block) {
          // TreeMaskMode::QLEN_ONLY: prefix columns (< seq_len_prefix) are fully visible; extend columns use tree_mask.
          const int col_start = std::max(0, seq_len_prefix - n);
          const int ext_col_base = n + col_start - seq_len_prefix;
          const bool* __restrict__ mask_base =
              tree_mask + (static_cast<int64_t>(bs) * seq_len_extend + m) * seq_len_extend + ext_col_base;
          for (int row = 0; row < m_size; ++row) {
            float* __restrict__ row_ptr = s_i + row * BLOCK_N;
            const bool* __restrict__ mask_ptr = mask_base + static_cast<int64_t>(row) * seq_len_extend;
            for (int col = col_start; col < n_size; ++col) {
              if (!mask_ptr[col - col_start]) {
                row_ptr[col] = -std::numeric_limits<float>::infinity();
              }
            }
          }
        }

        for (int row = 0; row < m_size; ++row) {
          const int q_pos = seq_len_prefix + m + row;
          int valid_n = is_causal_block ? std::min(n_size, std::max(0, q_pos - n + 1)) : n_size;
          if (is_swa_block) {
            const int swa_mask_cols = std::max(0, q_pos - static_cast<int>(sliding_window_size) + 1 - n);
            if (swa_mask_cols >= valid_n) {
              valid_n = 0;
            } else if (swa_mask_cols > 0) {
              fill_stub(s_i + row * BLOCK_N, -std::numeric_limits<float>::infinity(), swa_mask_cols);
            }
          }
          flash_attn_softmax<scalar_t, BLOCK_M, BLOCK_N>::apply(
              s_i,
              s_delta,
              v_prime,
              s_prime,
              m_prime,
              m_size,
              valid_n,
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
          pack_v_range<scalar_t, packed_t, index_t>(
              Btmp,
              v_buffer,
              v_buf_scale,
              v_extend,
              req_to_token_row,
              head_kv_id,
              n,
              n_size,
              p_end,
              seq_len_prefix,
              seq_extend_start_loc,
              kv_offset,
              head_size_v,
              v_strideN,
              v_strideH,
              ve_strideN,
              ve_strideH);
          if (n_size < padded_n_size) {
            const int64_t packed_rows = (n_size + 1) >> 1;
            const int64_t target_rows = padded_n_size >> 1;
            if (packed_rows < target_rows) {
              fill_stub(Btmp + packed_rows * head_size_v * 2, 0.f, (target_rows - packed_rows) * head_size_v * 2);
            }
          }
          v_blk_ptr = Btmp;
        }

        // V' <- s_delta @ V + V'
        at::native::cpublas::brgemm(
            /* M     */ m_size,
            /* N     */ head_size_v,
            /* K     */ padded_n_size,
            /* lda   */ BLOCK_N,
            /* ldb   */ head_size_v,
            /* ldc   */ head_size_v,
            /* add_C */ n > kv_start,
            /* A     */ s_delta,
            /* B     */ v_blk_ptr,
            /* C     */ v_prime);
      }

      scalar_t* __restrict__ out_ptr = o_extend + (seq_extend_start_loc + m) * o_strideM + head_id * o_strideH;
      for (int row = 0; row < m_size; ++row) {
        if (has_sink) {
          s_prime[row] += std::exp(static_cast<float>(sinks[head_id]) - m_prime[row]);
        }
        const float s = s_prime[row] > 0.f ? 1.f / s_prime[row] : 0.f;
        copy_stub<scalar_t>(out_ptr + row * o_strideM, v_prime + row * head_size_v, s, head_size_v);
      }

      data_index_step(head_kv_id, num_heads_kv, group_id, num_groups, q_blk, total_q_blocks);
    }
    at::native::cpublas::brgemm_release();
  });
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

template <typename scalar_t, typename packed_t, typename index_t, int BLOCK_M, int BLOCK_N>
void extend_attention_kernel_impl(
    scalar_t* __restrict__ o_extend,
    const scalar_t* __restrict__ q_extend,
    const scalar_t* __restrict__ k_extend,
    const scalar_t* __restrict__ v_extend,
    const packed_t* __restrict__ k_buffer,
    const packed_t* __restrict__ v_buffer,
    const float* __restrict__ k_buf_scale,
    const float* __restrict__ v_buf_scale,
    const index_t* __restrict__ req_to_token,
    const int64_t* __restrict__ req_pool_indices,
    const int64_t* __restrict__ seq_lens,
    const int64_t* __restrict__ encoder_lens,
    const index_t* __restrict__ extend_seq_lens,
    const index_t* __restrict__ extend_start_loc,
    const scalar_t* __restrict__ sinks,
    const bool* __restrict__ tree_mask,
    int num_seqs,
    int num_heads,
    int num_heads_kv,
    int head_size,
    int head_size_v,
    int q_strideM,
    int q_strideH,
    int ke_strideN,
    int ke_strideH,
    int ve_strideN,
    int ve_strideH,
    int k_strideN,
    int k_strideH,
    int v_strideN,
    int v_strideH,
    float sm_scale,
    int max_num_reqs,
    int max_context_len,
    int max_len_extend,
    int num_threads,
    int64_t total_kv_padded_tokens,
    int64_t sliding_window_size,
    bool is_prefix_skipped,
    bool is_cross_attn,
    bool is_causal,
    bool kv_from_cache,
    bool has_encoder_lens,
    bool has_sink,
    bool use_prepack) {
  int total_kv_chunks = 0;
  int total_q_blocks = 0;
  for (int bs = 0; bs < num_seqs; ++bs) {
    const int sl = static_cast<int>(seq_lens[bs]);
    const int esl = static_cast<int>(extend_seq_lens[bs]);
    const int psl = sl - esl;
    TORCH_CHECK(psl >= 0, "prefix len < 0!");
    TORCH_CHECK(req_pool_indices[bs] < max_num_reqs, "req_pool_id out of scope!");
    if (is_prefix_skipped) {
      TORCH_CHECK(psl == 0, "extend attention: expect seq_len_prefix to be 0, got ", psl);
    }
    if (tree_mask != nullptr) {
      TORCH_CHECK(
          esl == max_len_extend,
          "extend attention: tree_mask requires uniform extend_seq_lens, got ",
          esl,
          " vs ",
          max_len_extend);
    }
    total_q_blocks += div_up(esl, BLOCK_M);
    if (use_prepack) {
      const int nb_cnt = div_up(sl, BLOCK_N);
      for (int nb = 0; nb < nb_cnt; ++nb) {
        const int blk_len = std::min(BLOCK_N, sl - nb * BLOCK_N);
        total_kv_chunks += div_up(blk_len, kPrepackSubChunk);
      }
    }
  }
  if (total_q_blocks == 0) {
    return;
  }

  const size_t sz = per_thread_buffer_bytes<BLOCK_M, BLOCK_N>(head_size, head_size_v, use_prepack);
  cpu::Workspace ws;
  // M-invariant per-thread scratch first, then metadata and optional prepacked K/V buffers.
  const size_t off_buf = ws.reserve_bytes(static_cast<size_t>(num_threads) * sz);
  const size_t off_q_blk = ws.reserve<int32_t>(static_cast<size_t>(total_q_blocks) * 2);
  const size_t off_q_cost = ws.reserve<int64_t>(static_cast<size_t>(total_q_blocks) + 1);
  const size_t off_kv_off = use_prepack ? ws.reserve<int64_t>(num_seqs) : 0;
  const size_t off_kv_chk = use_prepack ? ws.reserve<int32_t>(static_cast<size_t>(total_kv_chunks) * 3) : 0;
  const size_t off_kp =
      use_prepack ? ws.reserve<scalar_t>(static_cast<size_t>(num_heads_kv) * total_kv_padded_tokens * head_size) : 0;
  const size_t off_vp =
      use_prepack ? ws.reserve<scalar_t>(static_cast<size_t>(num_heads_kv) * total_kv_padded_tokens * head_size_v) : 0;
  ws.allocate();

  int32_t* q_blocks_ptr = ws.ptr<int32_t>(off_q_blk);
  int64_t* q_cost_ptr = ws.ptr<int64_t>(off_q_cost);
  int64_t* kv_seq_off_ptr = use_prepack ? ws.ptr<int64_t>(off_kv_off) : nullptr;
  int32_t* kv_chunks_ptr = use_prepack ? ws.ptr<int32_t>(off_kv_chk) : nullptr;

  int64_t cur_off = 0;
  int chk_i = 0;
  int qb_i = 0;
  int64_t acc_cost = 0;
  q_cost_ptr[0] = 0;
  for (int bs = 0; bs < num_seqs; ++bs) {
    const int sl = static_cast<int>(seq_lens[bs]);
    const int esl = static_cast<int>(extend_seq_lens[bs]);
    const int psl = sl - esl;
    const int kv_total = is_cross_attn ? static_cast<int>(encoder_lens[bs]) : sl;
    if (use_prepack) {
      kv_seq_off_ptr[bs] = cur_off;
      cur_off += (static_cast<int64_t>(sl) + 15) & ~int64_t(15);
      const int nb_cnt = div_up(sl, BLOCK_N);
      for (int nb = 0; nb < nb_cnt; ++nb) {
        const int blk_len = std::min(BLOCK_N, sl - nb * BLOCK_N);
        const int n_subs = div_up(blk_len, kPrepackSubChunk);
        for (int sub = 0; sub < n_subs; ++sub) {
          kv_chunks_ptr[chk_i * 3 + 0] = bs;
          kv_chunks_ptr[chk_i * 3 + 1] = nb;
          kv_chunks_ptr[chk_i * 3 + 2] = sub;
          ++chk_i;
        }
      }
    }
    const int mb_cnt = div_up(esl, BLOCK_M);
    for (int mb = 0; mb < mb_cnt; ++mb) {
      const int mb_idx = (!is_cross_attn && is_causal && sliding_window_size <= 0)
                             ? ((mb & 1) ? (mb_cnt - 1 - (mb >> 1)) : (mb >> 1))
                             : mb;
      const int m = mb_idx * BLOCK_M;
      const int m_len = std::min(BLOCK_M, esl - m);
      const int kv_e = (!is_cross_attn && is_causal) ? std::min(kv_total, psl + m + m_len) : kv_total;
      const int kv_s = (!is_cross_attn && sliding_window_size > 0)
                           ? (std::max(0, psl + m - static_cast<int>(sliding_window_size) + 1) / BLOCK_N) * BLOCK_N
                           : 0;
      q_blocks_ptr[qb_i * 2 + 0] = bs;
      q_blocks_ptr[qb_i * 2 + 1] = mb_idx;
      acc_cost += static_cast<int64_t>(m_len) * std::max(16, kv_e - kv_s);
      q_cost_ptr[++qb_i] = acc_cost;
    }
  }

  AT_DISPATCH_BOOL(use_prepack, USE_PREPACK, [&] {
    extend_attention_kernel_impl<scalar_t, packed_t, index_t, BLOCK_M, BLOCK_N, USE_PREPACK>(
        o_extend,
        q_extend,
        k_extend,
        v_extend,
        k_buffer,
        v_buffer,
        k_buf_scale,
        v_buf_scale,
        req_to_token,
        req_pool_indices,
        seq_lens,
        encoder_lens,
        extend_seq_lens,
        extend_start_loc,
        ws.ptr<void>(off_buf),
        USE_PREPACK ? ws.ptr<scalar_t>(off_kp) : nullptr,
        USE_PREPACK ? ws.ptr<scalar_t>(off_vp) : nullptr,
        kv_seq_off_ptr,
        kv_chunks_ptr,
        q_blocks_ptr,
        q_cost_ptr,
        total_kv_chunks,
        total_q_blocks,
        total_kv_padded_tokens,
        sinks,
        tree_mask,
        num_heads,
        num_heads_kv,
        head_size,
        head_size_v,
        q_strideM,
        q_strideH,
        ke_strideN,
        ke_strideH,
        ve_strideN,
        ve_strideH,
        k_strideN,
        k_strideH,
        v_strideN,
        v_strideH,
        sm_scale,
        max_context_len,
        sz,
        sliding_window_size,
        is_cross_attn,
        is_causal,
        kv_from_cache,
        has_encoder_lens,
        has_sink);
  });
}

// k_row: [n_size, qk_nope_head_dim + qk_rope_head_dim] and v_row: [n_size, head_size_v] for one head;
// the values equal `bmm_cpu`'s (same 32 x 32 blocks, fp32 accumulation over kv_lora_rank, one rounding).
template <typename scalar_t, typename index_t>
inline void up_project_block(
    scalar_t* __restrict__ k_row,
    scalar_t* __restrict__ v_row,
    scalar_t* __restrict__ a_tmp,
    float* __restrict__ c_tmp,
    const scalar_t* __restrict__ kv_buffer,
    const index_t* __restrict__ ind,
    const scalar_t* __restrict__ w_kc,
    const scalar_t* __restrict__ w_vc,
    int n_size,
    int kv_lora_rank,
    int qk_nope_head_dim,
    int qk_rope_head_dim,
    int head_size_v,
    int64_t kv_strideN) {
  constexpr int BLOCK_M = block_size_m();
  constexpr int BLOCK_N = block_size_n();
  const int head_size = qk_nope_head_dim + qk_rope_head_dim;

  for (int m = 0; m < n_size; m += BLOCK_M) {
    const int m_size = std::min(BLOCK_M, n_size - m);
    // rows of a block are often adjacent in the cache: read them in place
    bool contiguous = true;
    for (int r = 1; r < m_size; ++r) {
      contiguous &= ind[m + r] == ind[m] + r;
    }
    const scalar_t* A = kv_buffer + ind[m] * kv_strideN;
    int64_t lda = kv_strideN;
    if (!contiguous) {
      for (int r = 0; r < m_size; ++r) {
        std::memcpy(a_tmp + r * kv_lora_rank, kv_buffer + ind[m + r] * kv_strideN, kv_lora_rank * sizeof(scalar_t));
      }
      A = a_tmp;
      lda = kv_lora_rank;
    }
    // k_pe is shared by all heads
    for (int r = 0; r < m_size; ++r) {
      std::memcpy(
          k_row + (m + r) * head_size + qk_nope_head_dim,
          kv_buffer + ind[m + r] * kv_strideN + kv_lora_rank,
          qk_rope_head_dim * sizeof(scalar_t));
    }
    for (int nb = 0; nb < qk_nope_head_dim; nb += BLOCK_N) {
      at::native::cpublas::brgemm(
          m_size, BLOCK_N, kv_lora_rank, lda, BLOCK_N, BLOCK_N, false, A, w_kc + nb * kv_lora_rank, c_tmp);
      for (int r = 0; r < m_size; ++r) {
        copy_stub<scalar_t>(k_row + (m + r) * head_size + nb, c_tmp + r * BLOCK_N, 1.f, BLOCK_N);
      }
    }
    for (int nb = 0; nb < head_size_v; nb += BLOCK_N) {
      at::native::cpublas::brgemm(
          m_size, BLOCK_N, kv_lora_rank, lda, BLOCK_N, BLOCK_N, false, A, w_vc + nb * kv_lora_rank, c_tmp);
      for (int r = 0; r < m_size; ++r) {
        copy_stub<scalar_t>(v_row + (m + r) * head_size_v + nb, c_tmp + r * BLOCK_N, 1.f, BLOCK_N);
      }
    }
  }
}

// Not inlined: in the task loop GCC leaves the running-sum update unfused, where it emits an FMA in
// `extend_attention_kernel_impl`, and the outputs would differ from extend_attention_cpu's in the last bit.
template <typename scalar_t, int BLOCK_M, int BLOCK_N>
__attribute__((noinline)) void softmax_row(
    float* s_i,
    scalar_t* s_delta,
    float* v_prime,
    float* s_prime,
    float* m_prime,
    int m_size,
    int n_size,
    int padded_n_size,
    int head_size_v,
    float sm_scale,
    int row) {
  flash_attn_softmax<scalar_t, BLOCK_M, BLOCK_N>::apply(
      s_i, s_delta, v_prime, s_prime, m_prime, m_size, n_size, padded_n_size, head_size_v, sm_scale, row);
}

// Thread t runs the tasks [cuts[t], cuts[t + 1]) of [batches, num_heads, num_groups];
// every query block meets the key blocks in the order and with the arithmetic of `extend_attention_kernel_impl`,
// so the outputs equal extend_attention_cpu's on per-head K and V.
template <typename scalar_t, typename index_t, int BLOCK_M, int BLOCK_N>
void mla_extend_attention_kernel_impl(
    scalar_t* __restrict__ o_extend,
    const scalar_t* __restrict__ q_extend,
    const scalar_t* __restrict__ kv_buffer,
    const scalar_t* __restrict__ w_kc,
    const scalar_t* __restrict__ w_vc,
    const index_t* __restrict__ req_to_token,
    const int64_t* __restrict__ req_pool_indices,
    const int64_t* __restrict__ seq_lens,
    const index_t* __restrict__ extend_seq_lens,
    const index_t* __restrict__ extend_start_loc,
    char* __restrict__ buffer,
    const int* __restrict__ cuts,
    int num_threads,
    int batches,
    int num_heads,
    int num_groups,
    int kv_lora_rank,
    int qk_nope_head_dim,
    int qk_rope_head_dim,
    int head_size_v,
    int64_t q_strideM,
    int64_t q_strideH,
    int64_t o_strideM,
    int64_t o_strideH,
    int64_t kv_strideN,
    int64_t w_kc_strideH,
    int64_t w_vc_strideH,
    float sm_scale,
    int max_num_reqs,
    int max_context_len,
    int max_len_extend,
    int64_t buffer_size_per_thread) {
  const int head_size = qk_nope_head_dim + qk_rope_head_dim;
  const int MB = div_up(max_len_extend, BLOCK_M);
  const int MBG = div_up(MB, num_groups);

  at::parallel_for(0, num_threads, 0, [&](int64_t t_begin, int64_t t_end) {
    char* scratch = buffer + at::get_thread_num() * buffer_size_per_thread;
    auto carve = [&](int64_t bytes) {
      char* p = scratch;
      scratch += bytes;
      return p;
    };
    // s_i, s_delta: [BLOCK_M, BLOCK_N]; v_prime: [MBG * BLOCK_M, head_size_v]
    float* s_i = reinterpret_cast<float*>(carve(BLOCK_M * BLOCK_N * sizeof(float)));
    float* v_prime = reinterpret_cast<float*>(carve(int64_t(MBG) * BLOCK_M * head_size_v * sizeof(float)));
    float* s_prime = reinterpret_cast<float*>(carve(MBG * BLOCK_M * sizeof(float)));
    float* m_prime = reinterpret_cast<float*>(carve(MBG * BLOCK_M * sizeof(float)));
    float* c_tmp = reinterpret_cast<float*>(carve(block_size_m() * block_size_n() * sizeof(float)));
    scalar_t* s_delta = reinterpret_cast<scalar_t*>(carve(BLOCK_M * BLOCK_N * sizeof(scalar_t)));
    // k_packed: [head_size / 2, BLOCK_N, 2]; v_packed: [BLOCK_N / 2, head_size_v, 2]
    scalar_t* k_packed = reinterpret_cast<scalar_t*>(carve(BLOCK_N * head_size * sizeof(scalar_t)));
    scalar_t* v_packed = reinterpret_cast<scalar_t*>(carve(BLOCK_N * head_size_v * sizeof(scalar_t)));
    scalar_t* k_row = reinterpret_cast<scalar_t*>(carve(BLOCK_N * head_size * sizeof(scalar_t)));
    scalar_t* v_row = reinterpret_cast<scalar_t*>(carve(BLOCK_N * head_size_v * sizeof(scalar_t)));
    scalar_t* a_tmp = reinterpret_cast<scalar_t*>(carve(block_size_m() * kv_lora_rank * sizeof(scalar_t)));

    // the rows of v_packed past n_size meet zero weights: keep them finite
    fill_stub(v_packed, 0.f, BLOCK_N * head_size_v);
    fill_stub(s_delta, 0.f, BLOCK_M * BLOCK_N);

    for (int64_t t = t_begin; t < t_end; ++t) {
      int bs{0}, head_id{0}, group{0};
      data_index_init(cuts[t], bs, batches, head_id, num_heads, group, num_groups);
      for (int i = cuts[t]; i < cuts[t + 1]; ++i) {
        const int seq_len = seq_lens[bs];
        const int seq_len_extend = extend_seq_lens[bs];
        const int seq_len_prefix = seq_len - seq_len_extend;
        const int64_t seq_extend_start_loc = extend_start_loc[bs];
        const int req_pool_id = req_pool_indices[bs];
        TORCH_CHECK(seq_len_prefix >= 0, "prefix len < 0!");
        TORCH_CHECK(seq_len <= max_context_len, "seq_len out of scope!");
        TORCH_CHECK(req_pool_id < max_num_reqs, "req_pool_id out of scope!");

        const int mb_begin = group * MBG;
        const int mb_end = std::min(mb_begin + MBG, div_up(seq_len_extend, BLOCK_M));
        if (mb_begin < mb_end) {
          const index_t* ind = req_to_token + int64_t(req_pool_id) * max_context_len;
          const scalar_t* w_kc_h = w_kc + head_id * w_kc_strideH;
          const scalar_t* w_vc_h = w_vc + head_id * w_vc_strideH;
          const int rows = std::min(seq_len_extend, mb_end * BLOCK_M) - mb_begin * BLOCK_M;
          fill_stub(v_prime, 0.f, rows * head_size_v);
          fill_stub(s_prime, 0.f, rows);
          fill_stub(m_prime, -std::numeric_limits<scalar_t>::infinity(), rows);

          auto load_block = [&](const index_t* block_ind, int n_size) {
            up_project_block<scalar_t, index_t>(
                k_row,
                v_row,
                a_tmp,
                c_tmp,
                kv_buffer,
                block_ind,
                w_kc_h,
                w_vc_h,
                n_size,
                kv_lora_rank,
                qk_nope_head_dim,
                qk_rope_head_dim,
                head_size_v,
                kv_strideN);
            pack_vnni<scalar_t>(k_packed, k_row, n_size, head_size, head_size, BLOCK_N);
            pack_vnni2<scalar_t>(v_packed, v_row, n_size, head_size_v, head_size_v, head_size_v);
          };

          // query block mb against the keys [n, n + n_size) of the loaded block
          auto attend = [&](int mb, int n, int n_size, bool causal) {
            const int m = mb * BLOCK_M;
            const int m_size = std::min(BLOCK_M, seq_len_extend - m);
            const int padded_n_size = div_up(n_size, TILE_K) * TILE_K;
            const int r0 = m - mb_begin * BLOCK_M;
            const scalar_t* q_ptr = q_extend + (seq_extend_start_loc + m) * q_strideM + head_id * q_strideH;
            at::native::cpublas::brgemm(
                m_size, n_size, head_size, q_strideM, BLOCK_N, BLOCK_N, false, q_ptr, k_packed, s_i);
            // as in extend_attention_kernel_impl: mask [last_col + 1, n_size) of
            // each row, the whole row when its query precedes the block
            if (causal && n + n_size - 1 > m) {
              for (int row = 0; row < m_size; ++row) {
                const int last_col = std::max(m + row - n, -1);
                fill_stub(
                    s_i + row * BLOCK_N + last_col + 1, -std::numeric_limits<float>::infinity(), n_size - last_col - 1);
              }
            }
            for (int row = 0; row < m_size; ++row) {
              softmax_row<scalar_t, BLOCK_M, BLOCK_N>(
                  s_i,
                  s_delta,
                  v_prime + r0 * head_size_v,
                  s_prime + r0,
                  m_prime + r0,
                  m_size,
                  n_size,
                  padded_n_size,
                  head_size_v,
                  sm_scale,
                  row);
            }
            at::native::cpublas::brgemm(
                m_size,
                head_size_v,
                padded_n_size,
                BLOCK_N,
                head_size_v,
                head_size_v,
                true,
                s_delta,
                v_packed,
                v_prime + r0 * head_size_v);
          };

          // stage 1: the prefix
          for (int n = 0; n < seq_len_prefix; n += BLOCK_N) {
            const int n_size = std::min(BLOCK_N, seq_len_prefix - n);
            load_block(ind + n, n_size);
            for (int mb = mb_begin; mb < mb_end; ++mb) {
              attend(mb, n, n_size, false);
            }
          }
          // stage 2: the new tokens; query block mb attends the keys
          // [0, min(seq_len_extend, (mb + 1) * BLOCK_M))
          const int keys = std::min(seq_len_extend, mb_end * BLOCK_M);
          for (int n = 0; n < keys; n += BLOCK_N) {
            load_block(ind + seq_len_prefix + n, std::min(BLOCK_N, keys - n));
            for (int mb = mb_begin; mb < mb_end; ++mb) {
              const int mb_keys = std::min(seq_len_extend, (mb + 1) * BLOCK_M);
              if (n < mb_keys) {
                attend(mb, n, std::min(BLOCK_N, mb_keys - n), true);
              }
            }
          }

          scalar_t* out_ptr = o_extend + (seq_extend_start_loc + mb_begin * BLOCK_M) * o_strideM + head_id * o_strideH;
          for (int row = 0; row < rows; ++row) {
            copy_stub<scalar_t>(out_ptr + row * o_strideM, v_prime + row * head_size_v, 1 / s_prime[row], head_size_v);
          }
        }
        data_index_step(bs, batches, head_id, num_heads, group, num_groups);
      }
    }
    at::native::cpublas::brgemm_release();
  });
}

// Up-projecting one key for one head (gather, GEMM, packs) costs about as much as attending this many query rows
// to it; measured 280 to 330 on the DeepSeek V2 and V3 shapes.
constexpr int64_t kUpProjCost = 320;

// A task's work in (query row, key) pairs: kUpProjCost per key it up-projects
// plus the pairs its query blocks [mb_begin, mb_end) attend.
inline int64_t mla_task_work(int prefix, int extend, int mb_begin, int mb_end, int block_m) {
  mb_end = std::min(mb_end, div_up(extend, block_m));
  if (mb_begin >= mb_end) {
    return 0;
  }
  int64_t work = kUpProjCost * (prefix + std::min(extend, mb_end * block_m));
  for (int mb = mb_begin; mb < mb_end; ++mb) {
    work += int64_t(std::min(block_m, extend - mb * block_m)) * (prefix + std::min(extend, (mb + 1) * block_m));
  }
  return work;
}

// Thread t takes the contiguous tasks whose midpoint of running work lies in [t * W / T, (t + 1) * W / T);
// `work` is [batches, num_groups], the same for every head. Returns the busiest thread's work.
inline int64_t mla_split_tasks(
    const std::vector<int64_t>& work,
    int batches,
    int num_heads,
    int num_groups,
    int num_threads,
    std::vector<int>& cuts) {
  int64_t total = 0;
  for (int64_t w : work) {
    total += w;
  }
  total *= num_heads;
  const int num_tasks = batches * num_heads * num_groups;
  cuts.assign(num_threads + 1, num_tasks);
  cuts[0] = 0;
  int64_t run = 0, start = 0, busiest = 0;
  int t = 1;
  for (int i = 0; i < num_tasks && t < num_threads; ++i) {
    const int64_t w = work[i / (num_heads * num_groups) * num_groups + i % num_groups];
    while (t < num_threads && (2 * run + w) * num_threads >= 2 * t * total) {
      cuts[t++] = i;
      busiest = std::max(busiest, run - start);
      start = run;
    }
    run += w;
  }
  return std::max(busiest, total - start);
}

// Picks the group count with the least work on the busiest thread and fills `cuts` for it;
// every group up-projects its keys again, so the search stops once total / threads cannot beat the best.
template <typename index_t>
inline int mla_plan_tasks(
    const int64_t* seq_lens,
    const index_t* extend_seq_lens,
    int batches,
    int num_heads,
    int MB,
    int block_m,
    int num_threads,
    std::vector<int>& cuts) {
  std::vector<int64_t> work;
  std::vector<int> trial;
  int best_g = 0;
  int64_t best = 0;
  for (int g = 1; g <= MB; ++g) {
    const int MBG = div_up(MB, g);
    if (g > 1 && MBG == div_up(MB, g - 1)) {
      continue;  // the same groups as g - 1
    }
    work.assign(int64_t(batches) * g, 0);
    int64_t total = 0;
    for (int bs = 0; bs < batches; ++bs) {
      const int extend = extend_seq_lens[bs];
      const int prefix = seq_lens[bs] - extend;
      for (int gi = 0; gi < g; ++gi) {
        work[bs * g + gi] = mla_task_work(prefix, extend, gi * MBG, (gi + 1) * MBG, block_m);
        total += work[bs * g + gi];
      }
    }
    if (best_g > 0 && total * num_heads >= best * num_threads) {
      break;
    }
    const int64_t busiest = mla_split_tasks(work, batches, num_heads, g, num_threads, trial);
    if (best_g == 0 || busiest < best) {
      best_g = g;
      best = busiest;
      cuts.swap(trial);
    }
  }
  return best_g;
}

template <typename scalar_t, int BLOCK_M, int BLOCK_N>
inline int64_t resize_mla_extend_buffer(
    at::Tensor& buffer, int num_threads, int MBG, int head_size, int head_size_v, int kv_lora_rank) {
  static_assert(BLOCK_M <= BLOCK_N, "Make sure BLOCK_M <= BLOCK_N to prevent buffer overflows during causal masking");
  constexpr int64_t elem_size = sizeof(scalar_t);
  const int64_t size_per_thread =
      /* s_i      */ BLOCK_M * BLOCK_N * sizeof(float) +
      /* v_prime  */ int64_t(MBG) * BLOCK_M * head_size_v * sizeof(float) +
      /* s_prime  */ MBG * BLOCK_M * sizeof(float) +
      /* m_prime  */ MBG * BLOCK_M * sizeof(float) +
      /* c_tmp    */ block_size_m() * block_size_n() * sizeof(float) +
      /* s_delta  */ BLOCK_M * BLOCK_N * elem_size +
      /* k_packed */ BLOCK_N * head_size * elem_size +
      /* v_packed */ BLOCK_N * head_size_v * elem_size +
      /* k_row    */ BLOCK_N * head_size * elem_size +
      /* v_row    */ BLOCK_N * head_size_v * elem_size +
      /* a_tmp    */ block_size_m() * kv_lora_rank * elem_size;
  buffer.resize_({num_threads, size_per_thread});
  return size_per_thread;
}

}  // anonymous namespace

#define LAUNCH_EXTEND_ATTENTION_KERNEL(BLOCK_M, BLOCK_N)                       \
  extend_attention_kernel_impl<scalar_t, packed_t, index_t, BLOCK_M, BLOCK_N>( \
      o_extend.data_ptr<scalar_t>(),                                           \
      q_extend.data_ptr<scalar_t>(),                                           \
      k_extend.data_ptr<scalar_t>(),                                           \
      v_extend.data_ptr<scalar_t>(),                                           \
      k_buffer.data_ptr<packed_t>(),                                           \
      v_buffer.data_ptr<packed_t>(),                                           \
      k_buf_scale_ptr,                                                         \
      v_buf_scale_ptr,                                                         \
      req_to_token.data_ptr<index_t>(),                                        \
      req_pool_indices.data_ptr<int64_t>(),                                    \
      sl_ptr_meta,                                                             \
      encoder_lens_t.data_ptr<int64_t>(),                                      \
      extend_seq_lens.data_ptr<index_t>(),                                     \
      extend_start_loc.data_ptr<index_t>(),                                    \
      has_sink ? sinks.value().data_ptr<scalar_t>() : nullptr,                 \
      tree_mask_ptr,                                                           \
      num_seqs,                                                                \
      num_heads,                                                               \
      num_heads_kv,                                                            \
      head_size,                                                               \
      head_size_v,                                                             \
      q_strideM,                                                               \
      q_strideH,                                                               \
      ke_strideN,                                                              \
      ke_strideH,                                                              \
      ve_strideN,                                                              \
      ve_strideH,                                                              \
      k_strideN,                                                               \
      k_strideH,                                                               \
      v_strideN,                                                               \
      v_strideH,                                                               \
      sm_scale,                                                                \
      max_num_reqs,                                                            \
      max_context_len,                                                         \
      max_len_extend,                                                          \
      num_threads,                                                             \
      total_kv_padded_tokens,                                                  \
      sliding_window_size,                                                     \
      is_prefix_skipped,                                                       \
      is_cross_attn,                                                           \
      is_causal,                                                               \
      kv_from_cache,                                                           \
      has_encoder_lens,                                                        \
      has_sink,                                                                \
      use_prepack)

// q_extend, k_extend, v_extend, o_extend: contiguous tensors
// k_buffer, v_buffer: (prefix + extend) tensors in mem_manager
//
// q_extend: [num_tokens, num_heads, head_size]
// k_extend: [num_extend_tokens, num_heads, head_size]
// v_extend: [num_extend_tokens, num_heads, head_size]
// o_extend: [num_tokens, num_heads, head_size]
// k_buffer: [max_total_num_tokens, num_heads, head_size]
// v_buffer: [max_total_num_tokens, num_heads, head_size]
// req_to_token: [max_num_reqs, max_context_len] int32 or int64
// req_pool_indices: [num_seqs] int64
// seq_lens: [num_seqs] int64
// extend_seq_lens: [num_seqs]
// extend_start_loc: [num_seqs]
// encoder_lens: [num_seqs] int64 or None
// sinks: [num_heads] or None
// tree_mask: [num_seqs * max_len_extend * max_len_extend] bool or None (TreeMaskMode::QLEN_ONLY)
void extend_attention_cpu(
    at::Tensor& q_extend,
    const std::optional<at::Tensor>& k_extend_opt,
    const std::optional<at::Tensor>& v_extend_opt,
    at::Tensor& o_extend,
    at::Tensor& k_buffer,
    at::Tensor& v_buffer,
    double k_buf_scale,
    double v_buf_scale,
    at::Tensor& req_to_token,
    at::Tensor& req_pool_indices,
    at::Tensor& seq_lens,
    at::Tensor& extend_seq_lens,
    at::Tensor& extend_start_loc,
    int64_t max_len_extend,
    double sm_scale,
    double logit_cap,
    bool is_cross_attn,
    int64_t sliding_window_size,
    std::optional<at::Tensor> encoder_lens,
    std::optional<at::Tensor> sinks,
    std::optional<at::Tensor> tree_mask,
    bool is_causal = true) {
  TORCH_CHECK(k_extend_opt.has_value() == v_extend_opt.has_value(), "k_extend and v_extend must be given together");
  // A KV-shared layer (Gemma 4) passes no extend K/V - the layer it shares with
  // already wrote them to the cache, so this kernel masks causally itself. Cross
  // attention can also arrive without K/V but reads an encoder sequence that
  // carries no causal order, so it keeps its own path.
  const bool kv_from_cache = !is_cross_attn && !k_extend_opt.has_value();
  // unused when the range comes from the cache - bind them to the buffers
  if (max_len_extend <= 0) {
    max_len_extend = extend_seq_lens.max().item<int64_t>();
  }
  auto k_extend = k_extend_opt.has_value() ? k_extend_opt.value() : k_buffer;
  auto v_extend = v_extend_opt.has_value() ? v_extend_opt.value() : v_buffer;

  CHECK_LAST_DIM_CONTIGUOUS_INPUT(q_extend);
  CHECK_INPUT(o_extend);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(k_extend);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(v_extend);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(k_buffer);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(v_buffer);

  int num_seqs = seq_lens.size(0);
  int max_num_reqs = req_to_token.size(0);
  int max_context_len = req_to_token.size(1);
  int max_total_num_tokens = k_buffer.size(0);

  int num_heads = q_extend.size(1);
  int num_heads_kv = k_extend.size(1);
  int head_size = q_extend.size(2);
  int head_size_v = v_extend.size(2);

  // strides for q_extend, k_extend and v_extend
  int q_strideM = q_extend.stride(0);
  int q_strideH = q_extend.stride(1);
  int ke_strideN = k_extend.stride(0);
  int ke_strideH = k_extend.stride(1);
  int ve_strideN = v_extend.stride(0);
  int ve_strideH = v_extend.stride(1);

  // strides for k_buffer and v_buffer
  int k_strideN = k_buffer.stride(0);
  int k_strideH = k_buffer.stride(1);
  int v_strideN = v_buffer.stride(0);
  int v_strideH = v_buffer.stride(1);

  // check sizes
  CHECK_EQ(req_pool_indices.size(0), num_seqs);
  CHECK_EQ(extend_seq_lens.size(0), num_seqs);
  CHECK_EQ(extend_start_loc.size(0), num_seqs);
  CHECK_EQ(v_extend.size(1), num_heads_kv);
  CHECK_EQ(k_buffer.size(1), v_buffer.size(1));

  // MLA will skip prefix part
  const bool is_prefix_skipped = k_buffer.size(1) != num_heads_kv;

  // check index data types
  const auto index_dtype = req_to_token.scalar_type();
  TORCH_CHECK(
      index_dtype == at::kInt || index_dtype == at::kLong,
      "extend: expect req_to_token to be int32 or int64, got ",
      index_dtype);
  TORCH_CHECK(seq_lens.scalar_type() == at::kLong, "extend: expect req_lens to be int64, got ", seq_lens.scalar_type());
  TORCH_CHECK(
      req_pool_indices.scalar_type() == at::kLong,
      "extend: expect req_pool_indices to be int64, got ",
      req_pool_indices.scalar_type());
  TORCH_CHECK(
      extend_seq_lens.scalar_type() == index_dtype && extend_start_loc.scalar_type() == index_dtype,
      "extend: expect extend_seq_lens and extend_start_loc to have same dtype as req_to_token.");

  // D and DV need to be 32x as we transpose by 512-bit
  TORCH_CHECK(head_size % 32 == 0, "invalid head_size ", head_size);
  TORCH_CHECK(head_size_v % 32 == 0, "invalid head_size_v ", head_size_v);
  auto kv_dtype = k_buffer.scalar_type();
  if (kv_dtype == at::ScalarType::Float8_e4m3fn) {
    TORCH_CHECK(v_buffer.scalar_type() == kv_dtype, "k_buffer and v_buffer should have same data type");
    TORCH_CHECK(k_buf_scale > 0.0 && v_buf_scale > 0.0, "float8 static scales must be positive");
  }
  int num_threads = at::get_num_threads();
  if (num_seqs == 0 || max_len_extend == 0) {
    return;
  }
  float k_buf_scale_float = static_cast<float>(k_buf_scale);
  float v_buf_scale_float = static_cast<float>(v_buf_scale);
  const float* k_buf_scale_ptr = kv_dtype == at::ScalarType::Float8_e4m3fn ? &k_buf_scale_float : nullptr;
  const float* v_buf_scale_ptr = kv_dtype == at::ScalarType::Float8_e4m3fn ? &v_buf_scale_float : nullptr;

  bool has_encoder_lens = encoder_lens.has_value();
  // Since encoder_lens is not used when it is None, encoder_lens_t can be initialized as any tensor of int64_t dtype.
  at::Tensor encoder_lens_t = seq_lens;
  if (has_encoder_lens) {
    encoder_lens_t = encoder_lens.value();
    CHECK_EQ(encoder_lens_t.size(0), num_seqs);
  }
  bool has_sink = sinks.has_value();
  if (has_sink) {
    CHECK_DIM(1, sinks.value());
    CHECK_EQ(sinks.value().size(0), num_heads);
  }

  const bool* tree_mask_ptr = nullptr;
  if (tree_mask.has_value()) {
    const at::Tensor& tree_mask_t = tree_mask.value();
    CHECK_INPUT(tree_mask_t);
    TORCH_CHECK(
        tree_mask_t.scalar_type() == at::kBool, "extend: expect tree_mask to be bool, got ", tree_mask_t.scalar_type());
    TORCH_CHECK(
        tree_mask_t.numel() == static_cast<int64_t>(num_seqs) * max_len_extend * max_len_extend,
        "extend: expect tree_mask numel to be num_seqs * max_len_extend^2 = ",
        static_cast<int64_t>(num_seqs) * max_len_extend * max_len_extend,
        ", got ",
        tree_mask_t.numel());
    TORCH_CHECK(!is_cross_attn, "extend: tree_mask is not supported for cross attention");
    TORCH_CHECK(!kv_from_cache, "extend: tree_mask is not supported for KV-shared layers");
    // The window mask derives query positions from the row index
    // (seq_len_prefix + m + row), but tree-mask rows sit at their tree depth,
    // which is <= the row index; combining the two would over-mask the prefix.
    TORCH_CHECK(sliding_window_size <= 0, "extend: tree_mask is not supported with sliding window attention");
    tree_mask_ptr = tree_mask_t.data_ptr<bool>();
  }

  const int64_t* sl_ptr_meta = seq_lens.data_ptr<int64_t>();
  int64_t max_seq_len_kv = 0;
  int64_t total_kv_padded_tokens = 0;
  for (int bs = 0; bs < num_seqs; ++bs) {
    const int64_t sl = sl_ptr_meta[bs];
    TORCH_CHECK(sl <= max_context_len, "seq_len out of scope!");
    max_seq_len_kv = std::max(max_seq_len_kv, sl);
    total_kv_padded_tokens += (sl + 15) & ~int64_t(15);
  }

  // Choose BLOCK_M to keep >= 4 tasks per thread when possible, then decide global K/V prepack and BLOCK_N.
  const int64_t tasks_bm128 = static_cast<int64_t>(num_seqs) * num_heads * div_up(max_len_extend, int64_t(128));
  const int block_m =
      (max_len_extend <= 64) ? 32 : ((max_len_extend <= 512 || tasks_bm128 < 4 * num_threads) ? 64 : 128);
  const double avg_mb = static_cast<double>(div_up(max_len_extend, int64_t(block_m)));
  const int num_groups = num_heads / num_heads_kv;
  const double effective_reuse = (is_causal ? 0.5 * (avg_mb + 1.0) : avg_mb) * static_cast<double>(num_groups);
  const size_t prepack_bytes =
      static_cast<size_t>(num_heads_kv) * total_kv_padded_tokens * (head_size + head_size_v) * sizeof(uint16_t);
  const bool use_prepack = !is_cross_attn && tree_mask_ptr == nullptr && max_seq_len_kv > 64 &&
                           effective_reuse >= 2.0 && prepack_bytes <= kMaxExtendPrepackBytes;
  const int block_n =
      use_prepack ? (block_m == 32 ? 256 : (max_seq_len_kv >= 4096 ? 1024 : 512)) : (block_m == 32 ? 64 : 256);

  AT_DISPATCH_REDUCED_FLOATING_TYPES(q_extend.scalar_type(), "extend_attention_kernel", [&] {
    AT_DISPATCH_INDEX_TYPES(index_dtype, "extend_attention_indices", [&] {
      CPU_DISPATCH_PACKED_TYPES(k_buffer.scalar_type(), "extend_attention_packed_types", [&] {
        switch ((block_m << 12) | block_n) {
          case (32 << 12) | 64:
            LAUNCH_EXTEND_ATTENTION_KERNEL(32, 64);
            break;
          case (32 << 12) | 256:
            LAUNCH_EXTEND_ATTENTION_KERNEL(32, 256);
            break;
          case (64 << 12) | 256:
            LAUNCH_EXTEND_ATTENTION_KERNEL(64, 256);
            break;
          case (64 << 12) | 512:
            LAUNCH_EXTEND_ATTENTION_KERNEL(64, 512);
            break;
          case (64 << 12) | 1024:
            LAUNCH_EXTEND_ATTENTION_KERNEL(64, 1024);
            break;
          case (128 << 12) | 256:
            LAUNCH_EXTEND_ATTENTION_KERNEL(128, 256);
            break;
          case (128 << 12) | 512:
            LAUNCH_EXTEND_ATTENTION_KERNEL(128, 512);
            break;
          case (128 << 12) | 1024:
            LAUNCH_EXTEND_ATTENTION_KERNEL(128, 1024);
            break;
          default:
            TORCH_CHECK(false, "Unexpected extend attention block size: ", block_m, " x ", block_n);
        }
      });
    });
  });
}

#undef LAUNCH_EXTEND_ATTENTION_KERNEL

#define LAUNCH_MLA_EXTEND_ATTENTION_KERNEL(BLOCK_M, BLOCK_N)                                \
  do {                                                                                      \
    const int MB = div_up(int(max_len_extend), BLOCK_M);                                    \
    std::vector<int> cuts;                                                                  \
    const int num_groups = mla_plan_tasks<index_t>(                                         \
        seq_lens.data_ptr<int64_t>(),                                                       \
        extend_seq_lens.data_ptr<index_t>(),                                                \
        num_seqs,                                                                           \
        num_heads,                                                                          \
        MB,                                                                                 \
        BLOCK_M,                                                                            \
        num_threads,                                                                        \
        cuts);                                                                              \
    const int64_t sz = resize_mla_extend_buffer<scalar_t, BLOCK_M, BLOCK_N>(                \
        buffer, num_threads, div_up(MB, num_groups), head_size, head_size_v, kv_lora_rank); \
                                                                                            \
    mla_extend_attention_kernel_impl<scalar_t, index_t, BLOCK_M, BLOCK_N>(                  \
        o_extend.data_ptr<scalar_t>(),                                                      \
        q_extend.data_ptr<scalar_t>(),                                                      \
        kv_buffer.data_ptr<scalar_t>(),                                                     \
        w_kc.data_ptr<scalar_t>(),                                                          \
        w_vc.data_ptr<scalar_t>(),                                                          \
        req_to_token.data_ptr<index_t>(),                                                   \
        req_pool_indices.data_ptr<int64_t>(),                                               \
        seq_lens.data_ptr<int64_t>(),                                                       \
        extend_seq_lens.data_ptr<index_t>(),                                                \
        extend_start_loc.data_ptr<index_t>(),                                               \
        static_cast<char*>(buffer.data_ptr()),                                              \
        cuts.data(),                                                                        \
        num_threads,                                                                        \
        num_seqs,                                                                           \
        num_heads,                                                                          \
        num_groups,                                                                         \
        kv_lora_rank,                                                                       \
        qk_nope_head_dim,                                                                   \
        qk_rope_head_dim,                                                                   \
        head_size_v,                                                                        \
        q_extend.stride(0),                                                                 \
        q_extend.stride(1),                                                                 \
        o_extend.stride(0),                                                                 \
        o_extend.stride(1),                                                                 \
        kv_buffer.stride(0),                                                                \
        w_kc.stride(0),                                                                     \
        w_vc.stride(0),                                                                     \
        sm_scale,                                                                           \
        max_num_reqs,                                                                       \
        max_context_len,                                                                    \
        max_len_extend,                                                                     \
        sz);                                                                                \
  } while (0)

// MLA extend attention per head over the latent cache: causal, bfloat16, one latent KV head, head dims that are
// multiples of 32; no sliding window, logit cap, sinks, tree mask, FP8 cache or cross-attention.
// The new tokens' latent rows must already be in the cache.
//
// q_extend:  [num_tokens, num_heads, qk_nope_head_dim + qk_rope_head_dim]
// o_extend:  [num_tokens, num_heads, v_head_dim]
// kv_buffer: [max_total_num_tokens, 1, kv_lora_rank + qk_rope_head_dim]
// w_kc:      [num_heads, qk_nope_head_dim, kv_lora_rank]
// w_vc:      [num_heads, v_head_dim, kv_lora_rank]
//   W_UK^T and W_UV^T packed by `convert_weight_packed`; each head's rows must be
//   contiguous, the heads may be strided, so both can be views of the packed
//   kv_b_proj weight viewed as [num_heads, qk_nope_head_dim + v_head_dim, kv_lora_rank]
// req_to_token, req_pool_indices, seq_lens, extend_seq_lens, extend_start_loc,
// max_len_extend (-1: computed here): as for `extend_attention_cpu`
void mla_extend_attention_cpu(
    at::Tensor& q_extend,
    at::Tensor& o_extend,
    at::Tensor& kv_buffer,
    at::Tensor& w_kc,
    at::Tensor& w_vc,
    at::Tensor& req_to_token,
    at::Tensor& req_pool_indices,
    at::Tensor& seq_lens,
    at::Tensor& extend_seq_lens,
    at::Tensor& extend_start_loc,
    int64_t max_len_extend,
    double sm_scale) {
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(q_extend);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(o_extend);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(kv_buffer);
  CHECK_DIM(3, q_extend);
  CHECK_DIM(3, o_extend);
  CHECK_DIM(3, w_kc);
  CHECK_DIM(3, w_vc);

  // bfloat16 only: the dtype of the AMX-packed kv_b_proj weight it reads
  const auto st = q_extend.scalar_type();
  TORCH_CHECK(st == at::kBFloat16, "mla_extend: expect q_extend to be bfloat16, got ", st);
  TORCH_CHECK(
      o_extend.scalar_type() == st && kv_buffer.scalar_type() == st && w_kc.scalar_type() == st &&
          w_vc.scalar_type() == st,
      "mla_extend: expect q_extend, o_extend, kv_buffer, w_kc and w_vc to have the same dtype");

  if (max_len_extend <= 0) {
    max_len_extend = extend_seq_lens.max().item<int64_t>();
  }

  const int num_seqs = seq_lens.size(0);
  const int max_num_reqs = req_to_token.size(0);
  const int max_context_len = req_to_token.size(1);
  const int num_heads = q_extend.size(1);
  const int head_size = q_extend.size(2);
  const int qk_nope_head_dim = w_kc.size(1);
  const int kv_lora_rank = w_kc.size(2);
  const int qk_rope_head_dim = head_size - qk_nope_head_dim;
  const int head_size_v = w_vc.size(1);

  CHECK_EQ(kv_buffer.size(-1), kv_lora_rank + qk_rope_head_dim);
  CHECK_EQ(kv_buffer.numel(), kv_buffer.size(0) * kv_buffer.size(-1));
  CHECK_EQ(w_kc.size(0), num_heads);
  CHECK_EQ(w_vc.size(0), num_heads);
  CHECK_EQ(w_vc.size(2), kv_lora_rank);
  TORCH_CHECK(
      w_kc.stride(2) == 1 && w_kc.stride(1) == kv_lora_rank && w_vc.stride(2) == 1 && w_vc.stride(1) == kv_lora_rank,
      "mla_extend: expect the rows of each head of w_kc and w_vc to be contiguous");
  CHECK_EQ(o_extend.size(0), q_extend.size(0));
  CHECK_EQ(o_extend.size(1), num_heads);
  CHECK_EQ(o_extend.size(2), head_size_v);
  CHECK_EQ(req_pool_indices.size(0), num_seqs);
  CHECK_EQ(extend_seq_lens.size(0), num_seqs);
  CHECK_EQ(extend_start_loc.size(0), num_seqs);

  const auto index_dtype = req_to_token.scalar_type();
  TORCH_CHECK(
      index_dtype == at::kInt || index_dtype == at::kLong,
      "mla_extend: expect req_to_token to be int32 or int64, got ",
      index_dtype);
  TORCH_CHECK(
      seq_lens.scalar_type() == at::kLong, "mla_extend: expect seq_lens to be int64, got ", seq_lens.scalar_type());
  TORCH_CHECK(
      req_pool_indices.scalar_type() == at::kLong,
      "mla_extend: expect req_pool_indices to be int64, got ",
      req_pool_indices.scalar_type());
  TORCH_CHECK(
      extend_seq_lens.scalar_type() == index_dtype && extend_start_loc.scalar_type() == index_dtype,
      "mla_extend: expect extend_seq_lens and extend_start_loc to have same dtype as req_to_token.");

  // the packs transpose by 512-bit and the up-projection writes 32-wide blocks
  TORCH_CHECK(head_size % 32 == 0, "invalid head_size ", head_size);
  TORCH_CHECK(qk_nope_head_dim % 32 == 0, "invalid qk_nope_head_dim ", qk_nope_head_dim);
  TORCH_CHECK(head_size_v % 32 == 0, "invalid head_size_v ", head_size_v);
  TORCH_CHECK(kv_lora_rank % 32 == 0, "invalid kv_lora_rank ", kv_lora_rank);

  const int num_threads = at::get_num_threads();
  auto buffer = at::empty({}, q_extend.options().dtype(at::kChar));

  using scalar_t = at::BFloat16;
  AT_DISPATCH_INDEX_TYPES(index_dtype, "mla_extend_attention_indices", [&] {
    if (max_len_extend <= 256) {
      LAUNCH_MLA_EXTEND_ATTENTION_KERNEL(32, 64);
    } else if (max_len_extend <= 1024) {
      LAUNCH_MLA_EXTEND_ATTENTION_KERNEL(128, 256);
    } else if (max_len_extend <= 4096) {
      LAUNCH_MLA_EXTEND_ATTENTION_KERNEL(256, 768);
    } else {  // max_len_extend > 4096
      LAUNCH_MLA_EXTEND_ATTENTION_KERNEL(512, 768);
    }
  });
}
