#include "common.h"
#include "flash_attn.h"
#include "gemm.h"

namespace {

// [NOTE]: extend attention for CPU
//   1. BLOCK_M and BLOCK_N tuned for various seq lengths
//   2. can handle non-contiguous k_extend and v_extend
//   3. computes attention for prefix and extend separately
//   4. TODO: apply head dimension blocking to optimize GQA
//   5. optional tree mask for speculative decoding TARGET_VERIFY (EAGLE topk > 1):
//      `tree_mask` is a flat [batches * qlen * qlen] bool tensor in
//      TreeMaskMode::QLEN_ONLY layout, where qlen == extend_seq_lens[bs] ==
//      max_len_extend (uniform across the batch, equal to draft_token_num).
//      Row i = query draft token, column j = key draft token; true means query i
//      may attend key j (each row marks self + ancestors + root). The committed
//      prefix (stage 1) is implicitly fully visible to every draft token, which
//      is why the mask only covers the qlen x qlen new-token block; the GPU
//      FULL_MASK layout carries the prefix columns explicitly but they are
//      all-true for EAGLE. When tree_mask is absent, stage 2 falls back to the
//      plain causal mask (correct for non-spec extend and topk == 1 chains).
//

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
    const void* __restrict__ buffer,
    const scalar_t* __restrict__ sinks,
    const bool* __restrict__ tree_mask,
    int batches,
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
    int max_total_num_tokens,
    int max_len_extend,
    int buffer_size_per_thread,
    int64_t sliding_window_size,
    bool is_prefix_skipped,
    bool is_cross_attn,
    bool is_causal,
    bool kv_from_cache,
    bool has_encoder_lens,
    bool has_sink) {
  // strides
  const int o_strideM = num_heads * head_size_v;
  const int o_strideH = head_size_v;

  // we use same buffer for packed key and value
  const int ldb_tmp = std::max(head_size, head_size_v);

  const int num_groups = num_heads / num_heads_kv;
  TORCH_CHECK(num_groups * num_heads_kv == num_heads);

  // number of blocks along M
  int MB = div_up(max_len_extend, BLOCK_M);

  // parallel on [batches, num_heads, BM]
  at::parallel_for(0, batches * num_heads * MB, 0, [&](int begin, int end) {
    int bs{0}, head_id{0}, mb{0};
    data_index_init(begin, bs, batches, head_id, num_heads, mb, MB);

    int tid = at::get_thread_num();
    // s_i: [BLOCK_M, BLOCK_N]
    float* __restrict__ s_i = reinterpret_cast<float*>((char*)(buffer) + tid * buffer_size_per_thread);

    // v_prime: [BLOCK_M, head_size_v]
    float* __restrict__ v_prime = s_i + BLOCK_M * BLOCK_N;

    // s_delta: [BLOCK_M, BLOCK_N]
    scalar_t* __restrict__ s_delta = reinterpret_cast<scalar_t*>(v_prime + BLOCK_M * head_size_v);

    // Btmp: [BLOCK_N, max(head_size, head_size_v)]
    scalar_t* __restrict__ Btmp = reinterpret_cast<scalar_t*>(s_delta + BLOCK_M * BLOCK_N);

    // init Btmp just once for each thread to prevent NaN
    fill_stub(Btmp, 0.f, BLOCK_N * ldb_tmp);
    fill_stub(s_delta, 0.f, BLOCK_M * BLOCK_N);

    alignas(64) float s_prime[BLOCK_M];
    alignas(64) float m_prime[BLOCK_M];

    for (int i = begin; i < end; ++i) {
      // seq_len = prefix + extend
      int head_kv_id = head_id / num_groups;
      int seq_len = seq_lens[bs];
      int seq_len_extend = extend_seq_lens[bs];
      int seq_len_prefix = seq_len - seq_len_extend;
      int seq_extend_start_loc = extend_start_loc[bs];

      int req_pool_id = req_pool_indices[bs];
      const int64_t req_to_token_row_offset = static_cast<int64_t>(req_pool_id) * max_context_len;
      int kv_offset = (has_encoder_lens && (!is_cross_attn)) ? encoder_lens[bs] : 0;
      TORCH_CHECK(seq_len_prefix >= 0, "prefix len < 0!");
      TORCH_CHECK(seq_len <= max_context_len, "seq_len out of scope!");
      TORCH_CHECK(req_pool_id < max_num_reqs, "req_pool_id out of scope!");

      if (is_prefix_skipped) {
        TORCH_CHECK(seq_len_prefix == 0, "extend attention: expect seq_len_prefix to be 0, got ", seq_len_prefix);
      }

      if (tree_mask != nullptr) {
        // QLEN_ONLY layout assumes a uniform qlen across the batch (TARGET_VERIFY)
        TORCH_CHECK(
            seq_len_extend == max_len_extend,
            "extend attention: tree_mask requires uniform extend_seq_lens, got ",
            seq_len_extend,
            " vs ",
            max_len_extend);
      }

      // offset and size in MB
      int m = mb * BLOCK_M;
      int m_size = std::min(BLOCK_M, seq_len_extend - m);

      if (m_size <= 0) {
        data_index_step(bs, batches, head_id, num_heads, mb, MB);
        continue;
      }

      // get query
      const scalar_t* __restrict__ q_ptr = q_extend + (seq_extend_start_loc + m) * q_strideM + head_id * q_strideH;

      // init v', s' and m'
      fill_stub(v_prime, 0.f, m_size * head_size_v);
      fill_stub(s_prime, 0.f, m_size);
      fill_stub(m_prime, -std::numeric_limits<scalar_t>::infinity(), m_size);
      // stage 1: compute scores with prefix
      // kv_from_cache has no stage 2, so cover the extend range and stop at the diagonal
      int kv_start = 0;
      int kv_end = is_cross_attn ? encoder_lens[bs] : (kv_from_cache ? seq_len_prefix + m + m_size : seq_len_prefix);
      for (int n = kv_start; n < kv_end; n += BLOCK_N) {
        int n_size = std::min(BLOCK_N, kv_end - n);

        // `n_size` is K in 2nd gemm, pad to TILE_K;
        const int padded_n_size = div_up(n_size, TILE_K) * TILE_K;

        // get key and pack
        pack_vnni<scalar_t, packed_t, index_t>(
            /*    dst */ Btmp,
            /*    src */ k_buffer + head_kv_id * k_strideH,
            /* src_scale*/ k_buf_scale,
            /*    ind */ req_to_token + req_to_token_row_offset + n + kv_offset,
            /*     N  */ n_size,
            /*     K  */ head_size,
            /* ld_src */ k_strideN,
            /* ld_dst */ BLOCK_N);

        // calculate s_i <- Q @ K
        at::native::cpublas::brgemm(
            /* M     */ m_size,
            /* N     */ n_size,
            /* K     */ head_size,
            /* lda   */ q_strideM,
            /* ldb   */ BLOCK_N,
            /* ldc   */ BLOCK_N,
            /* add_C */ false,
            /* A     */ q_ptr,
            /* B     */ Btmp,
            /* C     */ s_i);

        for (int row = 0; row < m_size; ++row) {
          bool row_is_empty = false;
          if (kv_from_cache) {
            int first_future_col = seq_len_prefix + m + row + 1;
            if (n >= first_future_col) {
              row_is_empty = true;
            } else if (first_future_col < n + n_size) {
              fill_stub(
                  s_i + row * BLOCK_N + (first_future_col - n),
                  -std::numeric_limits<float>::infinity(),
                  n + n_size - first_future_col);
            }
          }
          if (!row_is_empty && sliding_window_size > 0) {
            int last_col = seq_len_prefix + row + m - sliding_window_size + 1;
            if (last_col >= n + n_size) {
              row_is_empty = true;
            } else {
              fill_stub(s_i + row * BLOCK_N, -std::numeric_limits<float>::infinity(), last_col - n);
            }
          }
          if (row_is_empty) {
            // s_delta is reused across blocks - zero an empty row rather than
            // skip it, or P @ V below applies the previous block's weights here
            fill_stub(s_delta + row * BLOCK_N, 0.f, padded_n_size);
            continue;
          }
          flash_attn_softmax<scalar_t, BLOCK_M, BLOCK_N>::apply(
              s_i, s_delta, v_prime, s_prime, m_prime, m_size, n_size, padded_n_size, head_size_v, sm_scale, row);
        }

        // get value and pack
        pack_vnni2<scalar_t, packed_t, index_t>(
            /*    dst */ Btmp,
            /*    src */ v_buffer + head_kv_id * v_strideH,
            /* src_scale*/ v_buf_scale,
            /*    ind */ req_to_token + req_to_token_row_offset + n + kv_offset,
            /*     K  */ n_size,
            /*     N  */ head_size_v,
            /* ld_src */ v_strideN,
            /* ld_dst */ head_size_v);

        // calculate V' <- s_delta @ V + V'
        at::native::cpublas::brgemm(
            /* M     */ m_size,
            /* N     */ head_size_v,
            /* K     */ padded_n_size,  // n_size
            /* lda   */ BLOCK_N,
            /* ldb   */ head_size_v,
            /* ldc   */ head_size_v,
            /* add_C */ true,
            /* A     */ s_delta,
            /* B     */ Btmp,
            /* C     */ v_prime);
      }  // loop with seq_len_prefix
      if (!is_cross_attn && !kv_from_cache) {
        // stage 2: compute the triangle part (or, when !is_causal, the full square)
        int num_keys = is_causal ? std::min(seq_len_extend, m + BLOCK_M) : seq_len_extend;
        for (int n = 0; n < num_keys; n += BLOCK_N) {
          int n_size = std::min(BLOCK_N, num_keys - n);

          // `n_size` is K in 2nd gemm, pad to TILE_K;
          const int padded_n_size = div_up(n_size, TILE_K) * TILE_K;

          // get key and pack
          pack_vnni<scalar_t>(
              /*    dst */ Btmp,
              /*    src */ k_extend + (seq_extend_start_loc + n) * ke_strideN + head_kv_id * ke_strideH,
              /*     N  */ n_size,
              /*     K  */ head_size,
              /* ld_src */ ke_strideN,
              /* ld_dst */ BLOCK_N);

          // calculate s_i <- Q @ K
          at::native::cpublas::brgemm(
              /* M     */ m_size,
              /* N     */ n_size,
              /* K     */ head_size,
              /* lda   */ q_strideM,
              /* ldb   */ BLOCK_N,
              /* ldc   */ BLOCK_N,
              /* add_C */ false,
              /* A     */ q_ptr,
              /* B     */ Btmp,
              /* C     */ s_i);

          // apply tree mask (speculative TARGET_VERIFY) or causal mask
          if (tree_mask != nullptr) {
            // [Note] tree mask for EAGLE topk > 1 (TreeMaskMode::QLEN_ONLY).
            // mask[bs][m + row][n + col] == false -> query draft token (m + row)
            // may not attend key draft token (n + col); set the score to -inf
            // before softmax. The tree mask subsumes the causal constraint:
            // ancestors always precede descendants in the draft token ordering,
            // so permitted keys satisfy j <= i and the causal `num_keys` bound
            // above remains valid.
            const bool* __restrict__ mask_base =
                tree_mask + (static_cast<int64_t>(bs) * seq_len_extend + m) * seq_len_extend + n;
            for (int row = 0; row < m_size; ++row) {
              float* __restrict__ row_ptr = s_i + row * BLOCK_N;
              const bool* __restrict__ mask_ptr = mask_base + static_cast<int64_t>(row) * seq_len_extend;
              for (int col = 0; col < n_size; ++col) {
                if (!mask_ptr[col]) {
                  row_ptr[col] = -std::numeric_limits<float>::infinity();
                }
              }
            }
          } else if (is_causal && n + n_size - 1 > m) {
            // apply causal mask
            // [Note] condition to apply causal mask.
            // Mask any block whose last key (n + n_size - 1) is strictly after the first query position (m), i.e. n +
            // n_size - 1 > m. The original condition was `num_keys - n <= BLOCK_N` (last n-block only). That was
            // correct when BLOCK_M <= BLOCK_N/2 because earlier n-blocks were guaranteed to contain only past keys.
            // With BLOCK_M=512, BLOCK_N=768:
            //   BLOCK_M > BLOCK_N/2, so the first n-block can contain future keys.
            //   Example: m=512 (mb=1), num_keys=1024, first n-block covers keys [0, 768).
            //   Query row=0 is at position 512, so keys 513..767 are future and must be
            //   masked — but `num_keys - 0 = 1024 > BLOCK_N` skips masking entirely,
            //   producing wrong (non-causal) attention for rows 0..254 of this m-block.
            for (int row = 0; row < m_size; ++row) {
              int last_col = m + row - n;
              // [Note] mask the entire row if last_col < 0.
              // Clamp to -1: when n > m + row every key in this block is a future
              // key, so the entire row should be masked.  Without this clamp,
              // last_col+1 <= 0 and fill_stub would write before row_ptr.
              last_col = std::max(last_col, -1);
              // fill [last_col + 1, n_size) to -inf
              float* row_ptr = s_i + row * BLOCK_N;
              fill_stub(row_ptr + last_col + 1, -std::numeric_limits<float>::infinity(), n_size - last_col - 1);
            }
          }

          for (int row = 0; row < m_size; ++row) {
            if (sliding_window_size > 0 && row + m + 1 >= n + sliding_window_size - 1 &&
                row + m + 1 < n + sliding_window_size + n_size) {
              fill_stub(
                  s_i + row * BLOCK_N, -std::numeric_limits<float>::infinity(), row + m - n - sliding_window_size + 1);
            } else if (sliding_window_size > 0 && row + m + 1 >= n + sliding_window_size) {
              continue;
            }
            flash_attn_softmax<scalar_t, BLOCK_M, BLOCK_N>::apply(
                s_i, s_delta, v_prime, s_prime, m_prime, m_size, n_size, padded_n_size, head_size_v, sm_scale, row);
          }

          // get value and pack
          pack_vnni2<scalar_t>(
              /*    dst */ Btmp,
              /*    src */ v_extend + (seq_extend_start_loc + n) * ve_strideN + head_kv_id * ve_strideH,
              /*     K  */ n_size,
              /*     N  */ head_size_v,
              /* ld_src */ ve_strideN,
              /* ld_dst */ head_size_v);

          // calculate V' <- s_delta @ V + V'
          at::native::cpublas::brgemm(
              /* M     */ m_size,
              /* N     */ head_size_v,
              /* K     */ padded_n_size,  // n_size
              /* lda   */ BLOCK_N,
              /* ldb   */ head_size_v,
              /* ldc   */ head_size_v,
              /* add_C */ true,
              /* A     */ s_delta,
              /* B     */ Btmp,
              /* C     */ v_prime);
        }  // loop with seq_len_extend
      }
      scalar_t* __restrict__ out_ptr = o_extend + (seq_extend_start_loc + m) * o_strideM + head_id * o_strideH;
      for (int row = 0; row < m_size; ++row) {
        if (has_sink) {
          s_prime[row] += std::exp(sinks[head_id] - m_prime[row]);
        }
        float s = 1 / s_prime[row];
        copy_stub<scalar_t>(out_ptr + row * o_strideM, v_prime + row * head_size_v, s, head_size_v);
      }

      // move to the next index
      data_index_step(bs, batches, head_id, num_heads, mb, MB);
    }
    at::native::cpublas::brgemm_release();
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

template <int BLOCK_M, int BLOCK_N>
inline int resize_buffer(at::Tensor& buffer, int num_threads, int head_size, int head_size_v) {
  static_assert(BLOCK_M <= BLOCK_N, "Make sure BLOCK_M <= BLOCK_N to prevent buffer overflows during causal masking");
  const int size_per_thread =
      /* s_i     */ BLOCK_M * BLOCK_N * sizeof(float) +
      /* v_prime */ BLOCK_M * head_size_v * sizeof(float) +
      /* s_delta */ BLOCK_M * BLOCK_N * sizeof(uint16_t) +
      /* Btmp    */ BLOCK_N * std::max(head_size, head_size_v) * sizeof(uint16_t);

  buffer.resize_({num_threads, size_per_thread});
  return size_per_thread;
}

#define LAUNCH_EXTEND_ATTENTION_KERNEL(BLOCK_M, BLOCK_N)                                   \
  do {                                                                                     \
    int sz = resize_buffer<BLOCK_M, BLOCK_N>(buffer, num_threads, head_size, head_size_v); \
                                                                                           \
    extend_attention_kernel_impl<scalar_t, packed_t, index_t, BLOCK_M, BLOCK_N>(           \
        o_extend.data_ptr<scalar_t>(),                                                     \
        q_extend.data_ptr<scalar_t>(),                                                     \
        k_extend.data_ptr<scalar_t>(),                                                     \
        v_extend.data_ptr<scalar_t>(),                                                     \
        k_buffer.data_ptr<packed_t>(),                                                     \
        v_buffer.data_ptr<packed_t>(),                                                     \
        k_buf_scale_ptr,                                                                   \
        v_buf_scale_ptr,                                                                   \
        req_to_token.data_ptr<index_t>(),                                                  \
        req_pool_indices.data_ptr<int64_t>(),                                              \
        seq_lens.data_ptr<int64_t>(),                                                      \
        encoder_lens_t.data_ptr<int64_t>(),                                                \
        extend_seq_lens.data_ptr<index_t>(),                                               \
        extend_start_loc.data_ptr<index_t>(),                                              \
        buffer.data_ptr(),                                                                 \
        sinks_tensor.data_ptr<scalar_t>(),                                                 \
        tree_mask_ptr,                                                                     \
        num_seqs,                                                                          \
        num_heads,                                                                         \
        num_heads_kv,                                                                      \
        head_size,                                                                         \
        head_size_v,                                                                       \
        q_strideM,                                                                         \
        q_strideH,                                                                         \
        ke_strideN,                                                                        \
        ke_strideH,                                                                        \
        ve_strideN,                                                                        \
        ve_strideH,                                                                        \
        k_strideN,                                                                         \
        k_strideH,                                                                         \
        v_strideN,                                                                         \
        v_strideH,                                                                         \
        sm_scale,                                                                          \
        max_num_reqs,                                                                      \
        max_context_len,                                                                   \
        max_total_num_tokens,                                                              \
        max_len_extend,                                                                    \
        sz,                                                                                \
        sliding_window_size,                                                               \
        is_prefix_skipped,                                                                 \
        is_cross_attn,                                                                     \
        is_causal,                                                                         \
        kv_from_cache,                                                                     \
        has_encoder_lens,                                                                  \
        has_sink);                                                                         \
  } while (0)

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
// tree_mask: [num_seqs * max_len_extend * max_len_extend] bool or None
//   TreeMaskMode::QLEN_ONLY tree mask for speculative TARGET_VERIFY; see [NOTE] 5 above.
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
  float k_buf_scale_float = static_cast<float>(k_buf_scale);
  float v_buf_scale_float = static_cast<float>(v_buf_scale);
  const float* k_buf_scale_ptr = kv_dtype == at::ScalarType::Float8_e4m3fn ? &k_buf_scale_float : nullptr;
  const float* v_buf_scale_ptr = kv_dtype == at::ScalarType::Float8_e4m3fn ? &v_buf_scale_float : nullptr;
  auto buffer = at::empty({}, q_extend.options().dtype(at::kChar));

  bool has_encoder_lens = encoder_lens.has_value();
  // Since encoder_lens is not used when it is None, encoder_lens_t can be initialized as any tensor of int64_t dtype.
  at::Tensor encoder_lens_t = seq_lens;
  if (has_encoder_lens) {
    encoder_lens_t = encoder_lens.value();
    CHECK_EQ(encoder_lens_t.size(0), num_seqs);
  }
  bool has_sink = sinks.has_value();
  at::Tensor sinks_tensor = has_sink ? sinks.value() : at::empty({num_heads}, q_extend.options());
  CHECK_DIM(1, sinks_tensor);
  CHECK_EQ(sinks_tensor.size(0), num_heads);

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

  AT_DISPATCH_REDUCED_FLOATING_TYPES(q_extend.scalar_type(), "extend_attention_kernel", [&] {
    AT_DISPATCH_INDEX_TYPES(index_dtype, "extend_attention_indices", [&] {
      CPU_DISPATCH_PACKED_TYPES(k_buffer.scalar_type(), "extend_attention_packed_types", [&] {
        if (max_len_extend <= 256) {
          LAUNCH_EXTEND_ATTENTION_KERNEL(32, 64);
        } else if (max_len_extend <= 1024) {
          LAUNCH_EXTEND_ATTENTION_KERNEL(128, 256);
        } else if (max_len_extend <= 4096) {
          LAUNCH_EXTEND_ATTENTION_KERNEL(256, 768);
        } else {  // max_len_extend > 4096
          LAUNCH_EXTEND_ATTENTION_KERNEL(512, 768);
        }
      });
    });
  });
}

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
