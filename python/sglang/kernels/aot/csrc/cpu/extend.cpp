#include "common.h"
#include "flash_attn.h"
#include "gemm.h"

namespace {

// [NOTE]: extend attention for CPU
//   1. BLOCK_M and BLOCK_N tuned for various seq lengths
//   2. can handle non-contiguous k_extend and v_extend
//   3. computes attention for prefix and extend separately
//   4. TODO: apply head dimension blocking to optimize GQA
//   5. skips and crops invisible Sliding Window tiles for causal self-attention
//   6. optional tree mask for speculative decoding TARGET_VERIFY (EAGLE topk > 1):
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
//   7. fuse the contiguous SWA mask with online softmax
//   8. reuse packed K/V within a query block using SWA micro-tiles
//

constexpr int MICRO_M = block_size_m();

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
    int64_t buffer_size_per_thread,
    int64_t sliding_window_size,
    bool is_prefix_skipped,
    bool is_cross_attn,
    bool is_causal,
    bool kv_from_cache,
    bool has_encoder_lens,
    bool has_sink,
    bool use_swa_micro_m) {
  // strides
  const int o_strideM = num_heads * head_size_v;
  const int o_strideH = head_size_v;

  const int num_groups = num_heads / num_heads_kv;
  TORCH_CHECK(num_groups * num_heads_kv == num_heads);
  // Number of blocks along M.
  int MB = div_up(max_len_extend, BLOCK_M);
  const int score_m = use_swa_micro_m ? MICRO_M : BLOCK_M;

  // Parallelize over [batch, head, M block].
  at::parallel_for(0, batches * num_heads * MB, 0, [&](int begin, int end) {
    const int tid = at::get_thread_num();
    // s_i: [BLOCK_M, BLOCK_N]
    float* __restrict__ s_i = reinterpret_cast<float*>((char*)(buffer) + tid * buffer_size_per_thread);
    // v_prime: [BLOCK_M, head_size_v]
    // Micro-tiles reuse a smaller score buffer.
    float* v_prime = s_i + score_m * BLOCK_N;
    // s_prime and m_prime: [BLOCK_M] online-softmax state
    float* s_prime = v_prime + int64_t(BLOCK_M) * head_size_v;
    float* m_prime = s_prime + BLOCK_M;
    // s_delta: [BLOCK_M, BLOCK_N]
    scalar_t* __restrict__ s_delta = reinterpret_cast<scalar_t*>(m_prime + BLOCK_M);
    // we use same buffer for packed key and value
    const int ldb_tmp = std::max(head_size, head_size_v);
    scalar_t* __restrict__ Btmp = reinterpret_cast<scalar_t*>(s_delta + score_m * BLOCK_N);
    scalar_t* Vtmp = use_swa_micro_m ? Btmp + int64_t(BLOCK_N) * head_size : Btmp;
    // Initialize the packing buffer once per thread to prevent NaNs in padding.
    fill_stub(Btmp, 0.f, BLOCK_N * (use_swa_micro_m ? head_size + head_size_v : ldb_tmp));
    fill_stub(s_delta, 0.f, score_m * BLOCK_N);

    int bs{0}, head_id{0}, mb{0};
    data_index_init(begin, bs, batches, head_id, num_heads, mb, MB);
    for (int i = begin; i < end; ++i) {
      // seq_len = prefix + extend
      const int head_kv_id = head_id / num_groups;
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

      // Initialize online-softmax state for this query tile.
      fill_stub(v_prime, 0.f, m_size * head_size_v);
      fill_stub(s_prime, 0.f, m_size);
      fill_stub(m_prime, -std::numeric_limits<scalar_t>::infinity(), m_size);
      // stage 1: compute scores with prefix
      // kv_from_cache has no stage 2, so cover the extend range and stop at the diagonal
      // The earliest query row determines the union of the visible windows.
      // Skip complete tiles first, then crop the boundary tile before packing.
      // Keep the original tile end positions and per-row masking.
      const bool has_window = sliding_window_size > 0;
      // Restrict boundary cropping to causal self-attention. Tree masks and
      // cross attention keep their existing path.
      const bool crop_window = has_window && !is_cross_attn && is_causal && tree_mask == nullptr;
      const auto first_window_key = [&](int64_t query) -> int64_t {
        return has_window ? std::max<int64_t>(0, query - sliding_window_size + 1) : 0;
      };

      // Skip complete KV tiles, preserving the original BLOCK_N boundaries.
      const auto window_block_start = [&](int64_t first_query, int key_end) -> int {
        const int64_t first_key = first_window_key(first_query);
        return first_key >= key_end ? key_end : static_cast<int>(first_key / BLOCK_N * BLOCK_N);
      };

      struct TileBounds {
        int n, n_size, row_begin, m_size;
      };

      // A row is useful iff its window intersects [n, n + n_size).
      // Return a contiguous row interval; states outside it must not change.
      // Crop invisible keys and query rows only for causal SWA.
      const auto window_rows = [&](int64_t first_query, int nb, int key_end, bool causal_upper) -> TileBounds {
        const int tile_end = nb + std::min(BLOCK_N, key_end - nb);
        const int n = crop_window ? static_cast<int>(std::max<int64_t>(nb, first_window_key(first_query))) : nb;
        const int n_size = tile_end - n;
        if (n_size <= 0 || !crop_window) {
          return {n, n_size, 0, n_size > 0 ? m_size : 0};
        }

        const int row_begin =
            causal_upper ? static_cast<int>(std::min<int64_t>(m_size, std::max<int64_t>(0, int64_t(n) - first_query)))
                         : 0;
        // Exclude trailing rows whose window starts at or beyond tile_end.
        const int64_t last_window_key = first_window_key(first_query + m_size - 1);
        // Only evaluate the subtraction when at least one trailing row is
        // outside the window. This also avoids overflow for very large W.
        int row_end = m_size;
        if (last_window_key >= tile_end) {
          row_end = static_cast<int>(std::max<int64_t>(0, int64_t(m_size) - (last_window_key - tile_end + 1)));
        }
        return {n, n_size, row_begin, std::max(0, row_end - row_begin)};
      };

      // Shared by the prefix/cache and dense extend stages. Query and key
      // positions must use the same logical coordinate system. Tree masks
      // are applied by the caller before entering this helper.
      const auto apply_tile_softmax = [&](int64_t first_query,
                                          int row_begin,
                                          int tile_m_size,
                                          int n,
                                          int n_size,
                                          int padded_n_size,
                                          bool causal_upper) {
        float* v_prime_tile = v_prime + int64_t(row_begin) * head_size_v;
        float* s_prime_tile = s_prime + row_begin;
        float* m_prime_tile = m_prime + row_begin;
        const auto softmax_row = [&](int row) {
          flash_attn_softmax<scalar_t, BLOCK_M, BLOCK_N>::apply(
              s_i,
              s_delta,
              v_prime_tile,
              s_prime_tile,
              m_prime_tile,
              tile_m_size,
              n_size,
              padded_n_size,
              head_size_v,
              sm_scale,
              row);
        };

        // All selected keys must be visible to every selected query row.
        // Keep the fast path outside the row loop; padding is still handled
        // by the original softmax and value-packing code.
        const int64_t last_query = first_query + tile_m_size - 1;
        const int64_t last_key = int64_t(n) + n_size - 1;
        const bool needs_causal_mask = causal_upper && last_key > first_query;
        const bool needs_window_mask = has_window && n < first_window_key(last_query);

        // Full Attention and SWA share the same unmasked softmax path.
        const bool unmasked = has_window ? crop_window && !needs_window_mask && last_key <= first_query
                                         : !is_cross_attn && tree_mask == nullptr && !needs_causal_mask;
        if (unmasked) {
          for (int row = 0; row < tile_m_size; ++row) {
            softmax_row(row);
          }
          return;
        }

        // Intersect the tile with each query's visible key interval.
        for (int row = 0; row < tile_m_size; ++row) {
          const int64_t query = first_query + row;
          const int64_t lo = needs_window_mask ? std::max<int64_t>(n, first_window_key(query)) : n;
          // A tile can straddle the causal boundary when BLOCK_M is large.
          const int64_t hi = needs_causal_mask ? std::min(last_key, query) : last_key;

          if (lo > hi) {
            // Leave the online state unchanged, but clear reused probabilities
            // before P @ V so stale weights cannot contribute to the output.
            fill_stub(s_delta + row * BLOCK_N, 0.f, padded_n_size);
            continue;
          }
          if (crop_window && (lo > n || hi < last_key)) {
            const int valid_begin = static_cast<int>(lo - n);
            const int valid_end = static_cast<int>(hi - n + 1);
            const int valid_size = valid_end - valid_begin;

            // Softmax sees only the visible logits. Keep the probability row
            // in the original BLOCK_N layout for P @ V, including its padding.
            flash_attn_softmax<scalar_t, BLOCK_M, BLOCK_N>::apply(
                s_i + valid_begin,
                s_delta + valid_begin,
                v_prime_tile,
                s_prime_tile,
                m_prime_tile,
                tile_m_size,
                valid_size,
                valid_size,
                head_size_v,
                sm_scale,
                row);

            scalar_t* prob_row = s_delta + row * BLOCK_N;
            fill_stub(prob_row, 0.f, valid_begin);
            fill_stub(prob_row + valid_end, 0.f, padded_n_size - valid_end);
            continue;
          }
          float* row_ptr = s_i + row * BLOCK_N;
          if (lo > n) {
            fill_stub(row_ptr, -std::numeric_limits<float>::infinity(), lo - n);
          }
          if (hi < last_key) {
            fill_stub(row_ptr + (hi - n + 1), -std::numeric_limits<float>::infinity(), last_key - hi);
          }
          softmax_row(row);
        }
      };

      const auto store_output = [&]() {
        scalar_t* __restrict__ out_ptr = o_extend + (seq_extend_start_loc + m) * o_strideM + head_id * o_strideH;
        for (int row = 0; row < m_size; ++row) {
          if (has_sink) {
            s_prime[row] += std::exp(sinks[head_id] - m_prime[row]);
          }
          float s = 1 / s_prime[row];
          copy_stub<scalar_t>(out_ptr + row * o_strideM, v_prime + int64_t(row) * head_size_v, s, head_size_v);
        }
      };

      const auto pad_packed_value = [&](scalar_t* dst, int n_size, int padded_n_size) {
        const int packed_rows = div_up(n_size, 2) * 2;
        if (packed_rows < padded_n_size) {
          fill_stub(dst + int64_t(packed_rows) * head_size_v, 0.f, (padded_n_size - packed_rows) * head_size_v);
        }
      };

      if (use_swa_micro_m) {
        // Local N-major traversal within the original BLOCK_M. Pack each KV
        // tile once and reuse it across MICRO_M query chunks. Keep online
        // softmax state for the original query block.
        const auto run_micro_stage =
            [&](int64_t first_query, int key_end, bool causal_upper, const auto& pack_key, const auto& pack_value) {
              const int kv_start = window_block_start(first_query, key_end);
              for (int nb = kv_start; nb < key_end; nb += BLOCK_N) {
                const auto [n, n_size, row_begin, tile_m_size] = window_rows(first_query, nb, key_end, causal_upper);
                if (tile_m_size <= 0) {
                  continue;
                }
                const int tile_end = n + n_size;
                const int padded_n_size = div_up(n_size, TILE_K) * TILE_K;
                pack_key(Btmp, n, n_size);
                pack_value(Vtmp, n, n_size);
                pad_packed_value(Vtmp, n_size, padded_n_size);
                const int row_end = row_begin + tile_m_size;
                for (int qm = row_begin / MICRO_M * MICRO_M; qm < row_end; qm += MICRO_M) {
                  const int qb = std::max(qm, row_begin);
                  const int qe = std::min(qm + MICRO_M, row_end);
                  const int64_t q_first = first_query + qb;
                  const int64_t q_last = first_query + qe - 1;
                  const int64_t first_key = std::max<int64_t>(n, first_window_key(q_first));
                  const int64_t last_key_exclusive = causal_upper ? std::min<int64_t>(tile_end, q_last + 1) : tile_end;
                  if (first_key >= last_key_exclusive) {
                    continue;
                  }
                  const int key_offset = static_cast<int>((first_key - n) / TILE_K * TILE_K);
                  const int sub_n = n + key_offset;
                  const int sub_n_size = static_cast<int>(last_key_exclusive - sub_n);
                  const int sub_padded_n_size = div_up(sub_n_size, TILE_K) * TILE_K;
                  // key_offset and the padded K dimension stay inside Vtmp.
                  const int sub_m_size = qe - qb;
                  const scalar_t* q_ptr = q_extend + (seq_extend_start_loc + m + qb) * q_strideM + head_id * q_strideH;

                  at::native::cpublas::brgemm(
                      /* M     */ sub_m_size,
                      /* N     */ sub_n_size,
                      /* K     */ head_size,
                      /* lda   */ q_strideM,
                      /* ldb   */ BLOCK_N,
                      /* ldc   */ BLOCK_N,
                      /* add_C */ false,
                      /* A     */ q_ptr,
                      /* B     */ Btmp + int64_t(key_offset) * 2,
                      /* C     */ s_i);

                  apply_tile_softmax(q_first, qb, sub_m_size, sub_n, sub_n_size, sub_padded_n_size, causal_upper);

                  at::native::cpublas::brgemm(
                      /* M     */ sub_m_size,
                      /* N     */ head_size_v,
                      /* K     */ sub_padded_n_size,
                      /* lda   */ BLOCK_N,
                      /* ldb   */ head_size_v,
                      /* ldc   */ head_size_v,
                      /* add_C */ true,
                      /* A     */ s_delta,
                      /* B     */ Vtmp + int64_t(key_offset) * head_size_v,
                      /* C     */ v_prime + int64_t(qb) * head_size_v);
                }
              }
            };

        // Stage 1: prefix or KV-shared attention.
        // Prefix and KV-shared layers use the indexed cache.
        const int64_t prefix_query = int64_t(seq_len_prefix) + m;
        const int kv_end = kv_from_cache ? seq_len_prefix + m + m_size : seq_len_prefix;
        run_micro_stage(
            prefix_query,
            kv_end,
            kv_from_cache,
            [&](scalar_t* dst, int n, int n_size) {
              pack_vnni<scalar_t, packed_t, index_t>(
                  dst,
                  k_buffer + head_kv_id * k_strideH,
                  k_buf_scale,
                  req_to_token + req_to_token_row_offset + n + kv_offset,
                  n_size,
                  head_size,
                  k_strideN,
                  BLOCK_N);
            },
            [&](scalar_t* dst, int n, int n_size) {
              pack_vnni2<scalar_t, packed_t, index_t>(
                  dst,
                  v_buffer + head_kv_id * v_strideH,
                  v_buf_scale,
                  req_to_token + req_to_token_row_offset + n + kv_offset,
                  n_size,
                  head_size_v,
                  v_strideN,
                  head_size_v);
            });

        if (!kv_from_cache) {
          // Stage 2: dense extend, with its original causal bounds.
          // Dense extend positions are relative to the new tokens.
          run_micro_stage(
              m,
              m + m_size,
              true,
              [&](scalar_t* dst, int n, int n_size) {
                pack_vnni<scalar_t>(
                    dst,
                    k_extend + (seq_extend_start_loc + n) * ke_strideN + head_kv_id * ke_strideH,
                    n_size,
                    head_size,
                    ke_strideN,
                    BLOCK_N);
              },
              [&](scalar_t* dst, int n, int n_size) {
                pack_vnni2<scalar_t>(
                    dst,
                    v_extend + (seq_extend_start_loc + n) * ve_strideN + head_kv_id * ve_strideH,
                    n_size,
                    head_size_v,
                    ve_strideN,
                    head_size_v);
              });
        }
        store_output();
        data_index_step(bs, batches, head_id, num_heads, mb, MB);
        continue;
      }

      // Stage 1: prefix, or the entire visible cache for KV-shared layers.
      const int64_t prefix_query = int64_t(seq_len_prefix) + m;
      const int kv_end =
          is_cross_attn ? encoder_lens[bs] : (kv_from_cache ? seq_len_prefix + m + m_size : seq_len_prefix);
      const int kv_start = is_cross_attn ? 0 : window_block_start(prefix_query, kv_end);
      for (int nb = kv_start; nb < kv_end; nb += BLOCK_N) {
        const auto [n, n_size, row_begin, tile_m_size] = window_rows(prefix_query, nb, kv_end, kv_from_cache);
        if (tile_m_size <= 0) {
          continue;
        }
        const int tile_m = m + row_begin;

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

        // Get the query rows selected by window_rows.
        const scalar_t* q_ptr = q_extend + (seq_extend_start_loc + tile_m) * q_strideM + head_id * q_strideH;
        float* v_prime_tile = v_prime + int64_t(row_begin) * head_size_v;

        // calculate s_i <- Q @ K
        at::native::cpublas::brgemm(
            /* M     */ tile_m_size,
            /* N     */ n_size,
            /* K     */ head_size,
            /* lda   */ q_strideM,
            /* ldb   */ BLOCK_N,
            /* ldc   */ BLOCK_N,
            /* add_C */ false,
            /* A     */ q_ptr,
            /* B     */ Btmp,
            /* C     */ s_i);

        apply_tile_softmax(
            int64_t(seq_len_prefix) + tile_m, row_begin, tile_m_size, n, n_size, padded_n_size, kv_from_cache);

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
        if (crop_window) {
          // VNNI packs pairs of K rows; PV may consume a larger TILE_K tail.
          pad_packed_value(Btmp, n_size, padded_n_size);
        }
        // calculate V' <- s_delta @ V + V'
        at::native::cpublas::brgemm(
            /* M     */ tile_m_size,
            /* N     */ head_size_v,
            /* K     */ padded_n_size,  // n_size
            /* lda   */ BLOCK_N,
            /* ldb   */ head_size_v,
            /* ldc   */ head_size_v,
            /* add_C */ true,
            /* A     */ s_delta,
            /* B     */ Btmp,
            /* C     */ v_prime_tile);
      }  // loop with seq_len_prefix
      if (!is_cross_attn && !kv_from_cache) {
        // stage 2: compute the triangle part (or, when !is_causal, the full square)
        int num_keys = is_causal ? std::min(seq_len_extend, m + BLOCK_M) : seq_len_extend;
        // Here key indices are relative to the extend sequence, not the prefix.
        const int extend_kv_start = window_block_start(m, num_keys);
        for (int nb = extend_kv_start; nb < num_keys; nb += BLOCK_N) {
          const auto [n, n_size, row_begin, tile_m_size] = window_rows(m, nb, num_keys, is_causal);
          if (tile_m_size <= 0) {
            continue;
          }
          const int tile_m = m + row_begin;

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

          // Get the query rows selected by window_rows.
          const scalar_t* q_ptr = q_extend + (seq_extend_start_loc + tile_m) * q_strideM + head_id * q_strideH;
          float* v_prime_tile = v_prime + int64_t(row_begin) * head_size_v;

          // calculate s_i <- Q @ K
          at::native::cpublas::brgemm(
              /* M     */ tile_m_size,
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
            const bool* __restrict__ mask_base =
                tree_mask + (static_cast<int64_t>(bs) * seq_len_extend + tile_m) * seq_len_extend + n;
            for (int row = 0; row < tile_m_size; ++row) {
              float* __restrict__ row_ptr = s_i + row * BLOCK_N;
              const bool* __restrict__ mask_ptr = mask_base + static_cast<int64_t>(row) * seq_len_extend;
              for (int col = 0; col < n_size; ++col) {
                if (!mask_ptr[col]) {
                  row_ptr[col] = -std::numeric_limits<float>::infinity();
                }
              }
            }
          }

          apply_tile_softmax(
              tile_m, row_begin, tile_m_size, n, n_size, padded_n_size, is_causal && tree_mask == nullptr);

          // get value and pack
          pack_vnni2<scalar_t>(
              /*    dst */ Btmp,
              /*    src */ v_extend + (seq_extend_start_loc + n) * ve_strideN + head_kv_id * ve_strideH,
              /*     K  */ n_size,
              /*     N  */ head_size_v,
              /* ld_src */ ve_strideN,
              /* ld_dst */ head_size_v);
          if (crop_window) {
            // VNNI packs pairs of K rows; PV may consume a larger TILE_K tail.
            pad_packed_value(Btmp, n_size, padded_n_size);
          }
          // calculate V' <- s_delta @ V + V'
          at::native::cpublas::brgemm(
              /* M     */ tile_m_size,
              /* N     */ head_size_v,
              /* K     */ padded_n_size,  // n_size
              /* lda   */ BLOCK_N,
              /* ldb   */ head_size_v,
              /* ldc   */ head_size_v,
              /* add_C */ true,
              /* A     */ s_delta,
              /* B     */ Btmp,
              /* C     */ v_prime_tile);
        }  // loop with seq_len_extend
      }
      store_output();
      // Move to the next batch/head/M tile.
      data_index_step(bs, batches, head_id, num_heads, mb, MB);
    }
    at::native::cpublas::brgemm_release();
  });
}

}  // anonymous namespace

template <int BLOCK_M, int BLOCK_N>
inline int64_t
resize_buffer(at::Tensor& buffer, int num_threads, int head_size, int head_size_v, bool use_swa_micro_m) {
  static_assert(BLOCK_M <= BLOCK_N, "Make sure BLOCK_M <= BLOCK_N to prevent buffer overflows during causal masking");
  const int64_t size_per_thread =
      /* s_i     */
      int64_t(use_swa_micro_m ? MICRO_M : BLOCK_M) * BLOCK_N * (sizeof(float) + sizeof(uint16_t)) +
      /* v_prime + s_prime + m_prime */
      int64_t(BLOCK_M) * (int64_t(head_size_v) + 2) * sizeof(float) +
      /* shared K/V packing buffer */
      int64_t(BLOCK_N) * (use_swa_micro_m ? int64_t(head_size) + head_size_v : std::max(head_size, head_size_v)) *
          sizeof(uint16_t);

  buffer.resize_({num_threads, size_per_thread});
  return size_per_thread;
}

#define LAUNCH_EXTEND_ATTENTION_KERNEL(BLOCK_M, BLOCK_N)                                                        \
  do {                                                                                                          \
    const bool use_swa_micro_m = enable_swa_micro_m && BLOCK_M > MICRO_M;                                       \
    int64_t sz = resize_buffer<BLOCK_M, BLOCK_N>(buffer, num_threads, head_size, head_size_v, use_swa_micro_m); \
                                                                                                                \
    extend_attention_kernel_impl<scalar_t, packed_t, index_t, BLOCK_M, BLOCK_N>(                                \
        o_extend.data_ptr<scalar_t>(),                                                                          \
        q_extend.data_ptr<scalar_t>(),                                                                          \
        k_extend.data_ptr<scalar_t>(),                                                                          \
        v_extend.data_ptr<scalar_t>(),                                                                          \
        k_buffer.data_ptr<packed_t>(),                                                                          \
        v_buffer.data_ptr<packed_t>(),                                                                          \
        k_buf_scale_ptr,                                                                                        \
        v_buf_scale_ptr,                                                                                        \
        req_to_token.data_ptr<index_t>(),                                                                       \
        req_pool_indices.data_ptr<int64_t>(),                                                                   \
        seq_lens.data_ptr<int64_t>(),                                                                           \
        encoder_lens_t.data_ptr<int64_t>(),                                                                     \
        extend_seq_lens.data_ptr<index_t>(),                                                                    \
        extend_start_loc.data_ptr<index_t>(),                                                                   \
        buffer.data_ptr(),                                                                                      \
        sinks_tensor.data_ptr<scalar_t>(),                                                                      \
        tree_mask_ptr,                                                                                          \
        num_seqs,                                                                                               \
        num_heads,                                                                                              \
        num_heads_kv,                                                                                           \
        head_size,                                                                                              \
        head_size_v,                                                                                            \
        q_strideM,                                                                                              \
        q_strideH,                                                                                              \
        ke_strideN,                                                                                             \
        ke_strideH,                                                                                             \
        ve_strideN,                                                                                             \
        ve_strideH,                                                                                             \
        k_strideN,                                                                                              \
        k_strideH,                                                                                              \
        v_strideN,                                                                                              \
        v_strideH,                                                                                              \
        sm_scale,                                                                                               \
        max_num_reqs,                                                                                           \
        max_context_len,                                                                                        \
        max_total_num_tokens,                                                                                   \
        max_len_extend,                                                                                         \
        sz,                                                                                                     \
        sliding_window_size,                                                                                    \
        is_prefix_skipped,                                                                                      \
        is_cross_attn,                                                                                          \
        is_causal,                                                                                              \
        kv_from_cache,                                                                                          \
        has_encoder_lens,                                                                                       \
        has_sink,                                                                                               \
        use_swa_micro_m);                                                                                       \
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
//   TreeMaskMode::QLEN_ONLY tree mask for speculative TARGET_VERIFY; see [NOTE] 6 above.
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

  // Only ordinary BF16 causal SWA uses micro-tiles; all other paths keep
  // the original score-buffer size and GEMM calls.
  const bool enable_swa_micro_m = sliding_window_size > 0 && !is_cross_attn && is_causal && tree_mask_ptr == nullptr &&
                                  !is_prefix_skipped && q_extend.scalar_type() == at::kBFloat16 &&
                                  kv_dtype == at::kBFloat16 && v_buffer.scalar_type() == at::kBFloat16;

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
