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
#include <cmath>
#include <cstring>
#include <limits>
#include <tuple>

#include "common.h"
#include "flash_attn.h"
#include "gemm.h"
#include "vec.h"
#include "workspace.h"

// [NB]: CPU AMX Sparse MLA Forward (`flash_mla_sparse_fwd_cpu`)
//
//  * Unified prefill & decode kernel for DeepSeek Sparse Attention (DSA) Absorbed MLA:
//    - GLM-5-Next NoPE MLA: d_qk = 256, d_v = 256 (d_rope = 0), H = 8..64, KPool tail topk.
//    - DeepSeek-V3.2 MLA:   d_qk = 576, d_v = 512 (d_rope = 64), H = 16..128.
//    - DeepSeek-V4.1 MLA:   d_qk = 512, d_v = 512, H = 64, attn_sink + topk_length.
//
//  * Supports both BF16 KV cache and packed DSA FP8 (`float8_e4m3fn`) KV cache with
//    fused online dequantization inside `pack_vnni_sparse_fp8` (zero temp BF16 buffer):
//      packed row = [NoPE fp8: d_nope B] [scales fp32: (d_nope/128)*4 B] [RoPE bf16: d_rope*2 B]
//
//  * Load-Once, Pack-Twice (FlashMLA / decode.cpp strategy) with adaptive L2-sized BLOCK_N:
//    - Selects BLOCK_N in {512, 256, 64} by per-split key count (keeps Btmp0+Btmp1 in 2 MB L2
//      and gives large K for P @ V AMX BRGEMM, cutting v_prime traffic & softmax calls up to 8x).
//    - AVX-512 fast-path validates 16 indices at a time and passes idx_row directly when all
//      indices in a chunk are valid (zero compaction copy).
//    - Supports head_block up to full num_heads (e.g., H = 128 on DSV3.2) by looping AMX
//      BRGEMM in 64-head sub-blocks over a single shared KV pack (eliminating 2x KV packing).
//
//  * Adaptive 1-Stage (Prefill) vs. 2-Stage Split-KV (Decode / small batch):
//    - All runtime/large scratch lives in cpu::Workspace (M-invariant per-thread scratch first,
//      M-dependent Split-KV partials second). Phase 1 writes directly to part_v (zero memcpy).
//
//  * Online softmax reuses `flash_attn_softmax<at::BFloat16>` (4-way AVX-512 vscalefps exp2),
//    with optional learnable `attn_sink` applied in the epilogue (natural-log LSE).
//
// [NB]: CPU Paged FP8 DSA KV Cache Dequantization (`dequantize_k_cache_paged_dsa_cpu`)
//
//  * Gathers packed FP8 DSA KV rows via `page_table_1_flattened` (supporting 2D/3D flat,
//    4D contiguous, and 4D non-packed `paged_layout` via caller-supplied row-offset lambda).
//  * Reuses `mm512_load_vec` (`vec_pack.h` / `CVT_FP8_TO_BF16_EXACT`) for bit-exact FP8 E4M3 -> BF16
//    dequantization, ahead-by-4 cacheline prefetching, and `common.h` `parallel_for` with
//    `kDequantParallelThreshold = 81920` elements to skip OpenMP fork/join on small T.

#if defined(CPU_CAPABILITY_AVX512)

namespace {

constexpr int kSparseMlaSmallBlockN = 64;
constexpr int kSparseMlaMaxKvSplits = 16;
constexpr int kDsaFp8GroupSize = 128;

#define MLA_DISPATCH_KV_TYPES(TYPE, ...)                                       \
  [&] {                                                                        \
    switch (TYPE) {                                                            \
      case at::ScalarType::BFloat16: {                                         \
        using packed_t = at::BFloat16;                                         \
        return __VA_ARGS__();                                                  \
      }                                                                        \
      case at::ScalarType::Float8_e4m3fn: {                                    \
        using packed_t = at::Float8_e4m3fn;                                    \
        return __VA_ARGS__();                                                  \
      }                                                                        \
      default:                                                                 \
        TORCH_CHECK(false, "flash_mla_sparse_fwd_cpu: unsupported kv dtype."); \
    }                                                                          \
  }()

// Fast-path AVX-512 index validation & compaction for a chunk of `n_raw` indices:
// Returns pointer to valid indices (either `idx_chunk` directly if all valid, or `valid_buf`)
// and writes the valid count to `n_valid`.
inline const int32_t* compact_and_validate_indices(
    const int32_t* __restrict__ idx_chunk,
    int n_raw,
    int64_t max_kv_tokens,
    int32_t* __restrict__ valid_buf,
    int& n_valid) {
  const __m512i vmax = _mm512_set1_epi32(static_cast<int32_t>(std::min<int64_t>(max_kv_tokens, INT32_MAX)));

  bool all_valid = true;
  int j = 0;
  for (; j <= n_raw - 16; j += 16) {
    const __m512i v = _mm512_loadu_si512(idx_chunk + j);
    const __mmask16 neg = _mm512_movepi32_mask(v);
    const __mmask16 ge_max = _mm512_cmpge_epi32_mask(v, vmax);
    TORCH_CHECK((~neg & ge_max) == 0, "flash_mla_sparse_fwd_cpu: kv index out of bounds (max=", max_kv_tokens, ")");
    if (neg != 0) {
      all_valid = false;
      break;
    }
  }
  if (all_valid && j < n_raw) {
    const __mmask16 tail_mask = static_cast<__mmask16>((1U << (n_raw - j)) - 1U);
    const __m512i v = _mm512_maskz_loadu_epi32(tail_mask, idx_chunk + j);
    const __mmask16 neg = _mm512_movepi32_mask(v) & tail_mask;
    const __mmask16 ge_max = _mm512_mask_cmpge_epi32_mask(tail_mask, v, vmax);
    TORCH_CHECK((~neg & ge_max) == 0, "flash_mla_sparse_fwd_cpu: kv index out of bounds (max=", max_kv_tokens, ")");
    if (neg != 0) {
      all_valid = false;
    }
  }

  if (all_valid) {
    n_valid = n_raw;
    return idx_chunk;
  }

  // Slow path: compact valid slots (idx >= 0) into valid_buf.
  int cnt = 0;
  for (int i = 0; i < n_raw; ++i) {
    const int32_t slot = idx_chunk[i];
    if (slot >= 0) {
      TORCH_CHECK(slot < max_kv_tokens, "flash_mla_sparse_fwd_cpu: kv index ", slot, " >= ", max_kv_tokens);
      valid_buf[cnt++] = slot;
    }
  }
  n_valid = cnt;
  return valid_buf;
}

// Load-once, pack-twice VNNI-2 kernel, partially specialized by (scalar_t, packed_t):
//   dst0 (K): [K/2, padded_n, 2]  (ld_dst0 = padded_n, multiple of 16)
//   dst1 (V): [padded_n/2, Kv, 2] (ld_dst1 = Kv)
template <typename scalar_t, typename packed_t>
struct pack_vnni_sparse {
  static inline void apply(
      scalar_t* __restrict__ /*dst0*/,
      scalar_t* __restrict__ /*dst1*/,
      const packed_t* __restrict__ /*src*/,
      const int32_t* __restrict__ /*valid_idx*/,
      int /*n_valid*/,
      int /*padded_n*/,
      int /*K*/,
      int /*Kv*/,
      int64_t /*kv_strideS*/) {
    TORCH_CHECK(false, "flash_mla_sparse_fwd_cpu: unsupported (q, kv) dtype combination.");
  }
};

template <>
struct pack_vnni_sparse<at::BFloat16, at::BFloat16> {
  static inline void apply(
      at::BFloat16* __restrict__ dst0,
      at::BFloat16* __restrict__ dst1,
      const at::BFloat16* __restrict__ src,
      const int32_t* __restrict__ valid_idx,
      int n_valid,
      int padded_n,
      int K,
      int Kv,
      int64_t kv_strideS) {
    const int NB = padded_n / 16;
    const int KB = K / 32;
    const int KBv = Kv / 32;
    const __m512i vzero = _mm512_setzero_si512();

    for (int nb = 0; nb < NB; ++nb) {
      const int nb_base = nb * 16;
      const int nb_size = std::min(n_valid - nb_base, 16);
      const int32_t* __restrict__ idx_blk = valid_idx + nb_base;

      // Precompute row pointers for this 16-token block to avoid repeated int64 multiply in kb loop.
      const at::BFloat16* row_ptrs[16];
      for (int n = 0; n < nb_size; ++n) {
        row_ptrs[n] = src + static_cast<int64_t>(idx_blk[n]) * kv_strideS;
      }

      for (int kb = 0; kb < KB; ++kb) {
        const int k_off = kb * 32;
        __m512i vinputs[16];

        int n = 0;
        for (; n < nb_size; ++n) {
          if (n + 4 < nb_size) {
            _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[n + 4] + k_off), _MM_HINT_T0);
          }
          vinputs[n] = _mm512_loadu_si512(row_ptrs[n] + k_off);
        }
        for (; n < 16; ++n) {
          vinputs[n] = vzero;
        }

        if (kb < KBv) {
          at::BFloat16* __restrict__ dst1_blk = dst1 + (nb * 8) * Kv * 2 + k_off * 2;
          for (int p = 0; p < 16; p += 2) {
            auto [d0, d1] = transpose_2x32_16bit(vinputs[p], vinputs[p + 1]);
            at::BFloat16* __restrict__ dst1_row = dst1_blk + (p >> 1) * Kv * 2;
            _mm512_storeu_si512(dst1_row, d0);
            _mm512_storeu_si512(dst1_row + 32, d1);
          }
        }

        transpose_16x16_32bit(vinputs);
        at::BFloat16* __restrict__ dst0_blk = dst0 + (kb * 16) * padded_n * 2 + nb_base * 2;
        for (int k = 0; k < 16; ++k) {
          _mm512_storeu_si512(dst0_blk + k * padded_n * 2, vinputs[k]);
        }
      }
    }
  }
};

// Packed DSA FP8 KV cache specialization (online dequant + VNNI-2 pack):
//   packed row layout (bytes):
//     [0 .. d_nope)                         : NoPE float8_e4m3fn
//     [d_nope .. d_nope + (d_nope/128)*4)   : per-128-group float32 scales
//     [d_nope + (d_nope/128)*4 .. end)      : RoPE bfloat16 (when d_rope > 0)
template <>
struct pack_vnni_sparse<at::BFloat16, at::Float8_e4m3fn> {
  static inline void apply(
      at::BFloat16* __restrict__ dst0,
      at::BFloat16* __restrict__ dst1,
      const at::Float8_e4m3fn* __restrict__ src_fp8,
      const int32_t* __restrict__ valid_idx,
      int n_valid,
      int padded_n,
      int K,
      int Kv,
      int64_t kv_strideS) {
    const uint8_t* __restrict__ src = reinterpret_cast<const uint8_t*>(src_fp8);
    const int NB = padded_n / 16;
    const int KB = K / 32;
    const int KBv = Kv / 32;
    const int num_scale_tiles = Kv / kDsaFp8GroupSize;
    const int rope_byte_base = Kv + num_scale_tiles * 4;
    const __m512i vzero = _mm512_setzero_si512();

    for (int nb = 0; nb < NB; ++nb) {
      const int nb_base = nb * 16;
      const int nb_size = std::min(n_valid - nb_base, 16);
      const int32_t* __restrict__ idx_blk = valid_idx + nb_base;

      const uint8_t* row_ptrs[16];
      for (int n = 0; n < nb_size; ++n) {
        row_ptrs[n] = src + static_cast<int64_t>(idx_blk[n]) * kv_strideS;
      }

      // NoPE: iterate by 128-dim scale group (4 x 32-dim kb blocks) so each scale is loaded once.
      // Fold kFP8_BIAS_F (1/256) into group_scales so we can use the fast CVT_FP8_TO_BF16 path
      // (avoiding Port-5 vpermw contention), masking out exact-zero FP8 lanes.
      const __m512i vmask_mag = _mm512_set1_epi16(0x7F);
      for (int g = 0; g < num_scale_tiles; ++g) {
        const int scale_byte_off = Kv + g * 4;
        float group_scales[16];
        for (int n = 0; n < nb_size; ++n) {
          float s = 0.f;
          std::memcpy(&s, row_ptrs[n] + scale_byte_off, sizeof(float));
          group_scales[n] = s * kFP8_BIAS_F;
        }

        for (int sub = 0; sub < 4; ++sub) {
          const int kb = g * 4 + sub;
          const int k_off = kb * 32;
          __m512i vinputs[16];

          int n = 0;
          for (; n < nb_size; ++n) {
            if (n + 4 < nb_size) {
              _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[n + 4] + k_off), _MM_HINT_T0);
            }
            const __m512 vs = _mm512_set1_ps(group_scales[n]);
            const __m256i fp8_32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_ptrs[n] + k_off));
            const __mmask32 nz = _mm512_test_epi16_mask(_mm512_cvtepu8_epi16(fp8_32), vmask_mag);
            const __m512i bf16_32 = _mm512_maskz_mov_epi16(nz, reinterpret_cast<__m512i>(CVT_FP8_TO_BF16(fp8_32)));
            const __m256i lo16 = _mm512_castsi512_si256(bf16_32);
            const __m256i hi16 = _mm512_extracti64x4_epi64(bf16_32, 1);
            const __m512 f_lo = _mm512_mul_ps(CVT_BF16_TO_FP32(lo16), vs);
            const __m512 f_hi = _mm512_mul_ps(CVT_BF16_TO_FP32(hi16), vs);
            vinputs[n] = reinterpret_cast<__m512i>(_mm512_cvtne2ps_pbh(f_hi, f_lo));
          }
          for (; n < 16; ++n) {
            vinputs[n] = vzero;
          }

          at::BFloat16* __restrict__ dst1_blk = dst1 + (nb * 8) * Kv * 2 + k_off * 2;
          for (int p = 0; p < 16; p += 2) {
            auto [d0, d1] = transpose_2x32_16bit(vinputs[p], vinputs[p + 1]);
            at::BFloat16* __restrict__ dst1_row = dst1_blk + (p >> 1) * Kv * 2;
            _mm512_storeu_si512(dst1_row, d0);
            _mm512_storeu_si512(dst1_row + 32, d1);
          }

          transpose_16x16_32bit(vinputs);
          at::BFloat16* __restrict__ dst0_blk = dst0 + (kb * 16) * padded_n * 2 + nb_base * 2;
          for (int k = 0; k < 16; ++k) {
            _mm512_storeu_si512(dst0_blk + k * padded_n * 2, vinputs[k]);
          }
        }
      }

      // RoPE tail stored directly as BF16
      for (int kb = KBv; kb < KB; ++kb) {
        const int rope_byte_off = rope_byte_base + (kb - KBv) * 64;
        __m512i vinputs[16];
        int n = 0;
        for (; n < nb_size; ++n) {
          if (n + 4 < nb_size) {
            _mm_prefetch(reinterpret_cast<const char*>(row_ptrs[n + 4] + rope_byte_off), _MM_HINT_T0);
          }
          vinputs[n] = _mm512_loadu_si512(row_ptrs[n] + rope_byte_off);
        }
        for (; n < 16; ++n) {
          vinputs[n] = vzero;
        }

        transpose_16x16_32bit(vinputs);
        at::BFloat16* __restrict__ dst0_blk = dst0 + (kb * 16) * padded_n * 2 + nb_base * 2;
        for (int k = 0; k < 16; ++k) {
          _mm512_storeu_si512(dst0_blk + k * padded_n * 2, vinputs[k]);
        }
      }
    }
  }
};

// Compute online-softmax attention over indices[kv_start .. kv_end) for heads [0 .. h_size).
// Supports arbitrary h_size (including H = 128 on DSV3.2) by sharing one KV pack across
// BLOCK_M-head BRGEMM sub-blocks.
// Returns true if at least one valid key was processed; false if all indices were invalid.
template <typename scalar_t, typename packed_t, int BLOCK_M, int BLOCK_N>
inline bool sparse_mla_accumulate_range(
    const scalar_t* __restrict__ q_ptr,
    int64_t q_strideH,
    int h_size,
    const packed_t* __restrict__ kv_ptr,
    int64_t kv_strideS,
    int64_t max_kv_tokens,
    const int32_t* __restrict__ idx_row,
    int kv_start,
    int kv_end,
    int d_qk,
    int d_v,
    float sm_scale,
    scalar_t* __restrict__ Btmp0,
    scalar_t* __restrict__ Btmp1,
    float* __restrict__ s_i,
    scalar_t* __restrict__ s_delta2,
    float* __restrict__ v_prime,
    float* __restrict__ s_prime,
    float* __restrict__ m_prime) {
  constexpr float NEG_INF = -std::numeric_limits<float>::infinity();
  for (int h = 0; h < h_size; ++h) {
    s_prime[h] = 0.f;
    m_prime[h] = NEG_INF;
  }

  alignas(64) int32_t valid_buf[BLOCK_N];

  bool is_first = true;
  for (int k0 = kv_start; k0 < kv_end; k0 += BLOCK_N) {
    const int n_raw = std::min(BLOCK_N, kv_end - k0);
    int n_valid = 0;
    const int32_t* valid_idx = compact_and_validate_indices(idx_row + k0, n_raw, max_kv_tokens, valid_buf, n_valid);
    if (n_valid == 0) {
      continue;
    }

    const int padded_n = div_up(n_valid, 16) * 16;

    pack_vnni_sparse<scalar_t, packed_t>::apply(
        Btmp0, Btmp1, kv_ptr, valid_idx, n_valid, padded_n, d_qk, d_v, kv_strideS);

    // Reuse packed Btmp0 / Btmp1 across all head sub-blocks (eliminating duplicate KV pack when H > BLOCK_M).
    for (int h0 = 0; h0 < h_size; h0 += BLOCK_M) {
      const int h_sub = std::min(BLOCK_M, h_size - h0);
      const scalar_t* __restrict__ q_sub = q_ptr + static_cast<int64_t>(h0) * q_strideH;
      float* __restrict__ vp_sub = v_prime + static_cast<int64_t>(h0) * d_v;
      float* __restrict__ sp_sub = s_prime + h0;
      float* __restrict__ mp_sub = m_prime + h0;

      // s_i [h_sub, padded_n] <- Q [h_sub, d_qk] @ K^T [d_qk, padded_n]
      at::native::cpublas::brgemm(
          /* M     */ h_sub,
          /* N     */ padded_n,
          /* K     */ d_qk,
          /* lda   */ q_strideH,
          /* ldb   */ padded_n,
          /* ldc   */ BLOCK_N,
          /* add_C */ false,
          /* A     */ q_sub,
          /* B     */ Btmp0,
          /* C     */ s_i);

      for (int h = 0; h < h_sub; ++h) {
        flash_attn_softmax<scalar_t, BLOCK_M, BLOCK_N>::apply(
            s_i, s_delta2, vp_sub, sp_sub, mp_sub, h_sub, n_valid, padded_n, d_v, sm_scale, h, is_first);
      }

      // v_prime [h_sub, d_v] <- s_delta2 [h_sub, padded_n] @ V [padded_n, d_v] (+ v_prime)
      at::native::cpublas::brgemm(
          /* M     */ h_sub,
          /* N     */ d_v,
          /* K     */ padded_n,
          /* lda   */ BLOCK_N,
          /* ldb   */ d_v,
          /* ldc   */ d_v,
          /* add_C */ !is_first,
          /* A     */ s_delta2,
          /* B     */ Btmp1,
          /* C     */ vp_sub);
    }

    is_first = false;
  }

  return !is_first;
}

// Finalize a single (t, h) head into BF16 out, FP32 max_logits, and natural-log FP32 lse.
inline void finalize_sparse_mla_head(
    at::BFloat16* __restrict__ out_row,
    float& max_logit_out,
    float& lse_out,
    const float* __restrict__ v_row,
    float m_val,
    float s_val,
    bool has_valid,
    int d_v,
    const float* __restrict__ sink_f32,
    const at::BFloat16* __restrict__ sink_bf16,
    int h_global) {
  constexpr float NEG_INF = -std::numeric_limits<float>::infinity();
  const bool has_sink = (sink_f32 != nullptr) || (sink_bf16 != nullptr);
  const float sink_val =
      has_sink ? (sink_f32 != nullptr ? sink_f32[h_global] : static_cast<float>(sink_bf16[h_global])) : NEG_INF;

  max_logit_out = has_valid ? m_val : NEG_INF;

  if (!has_valid || s_val == 0.f || m_val == NEG_INF) {
    fill_stub(out_row, 0.f, d_v);
    lse_out = has_sink ? sink_val : NEG_INF;
    return;
  }

  if (has_sink) {
    const float m_new = std::max(m_val, sink_val);
    const float scale_old = std::exp(m_val - m_new);
    const float denom = s_val * scale_old + std::exp(sink_val - m_new);
    copy_stub<at::BFloat16>(out_row, v_row, scale_old / denom, d_v);
    lse_out = m_new + std::log(denom);
  } else {
    copy_stub<at::BFloat16>(out_row, v_row, 1.f / s_val, d_v);
    lse_out = m_val + std::log(s_val);
  }
}

template <typename scalar_t, typename packed_t, int BLOCK_M, int BLOCK_N>
void flash_mla_sparse_fwd_impl(
    scalar_t* __restrict__ out,
    float* __restrict__ max_logits,
    float* __restrict__ lse,
    const scalar_t* __restrict__ q,
    const packed_t* __restrict__ kv,
    const int32_t* __restrict__ indices,
    const int32_t* __restrict__ topk_length,
    const float* __restrict__ sink_f32,
    const at::BFloat16* __restrict__ sink_bf16,
    int64_t num_tokens,
    int64_t num_heads,
    int64_t d_qk,
    int64_t d_v,
    int64_t topk,
    int64_t max_kv_tokens,
    int64_t q_strideT,
    int64_t q_strideH,
    int64_t kv_strideS,
    int64_t idx_strideT,
    int64_t block_h,
    int64_t num_kv_splits,
    float sm_scale) {
  const int num_threads = at::get_num_threads();
  const int64_t h_blocks = div_up(num_heads, block_h);
  const int64_t base_tasks = num_tokens * h_blocks;
  const int brgemm_h = static_cast<int>(std::min<int64_t>(block_h, BLOCK_M));

  // Reserve M-invariant per-thread scratch first, then M-dependent split-KV partials.
  const size_t btmp0_elems = static_cast<size_t>(d_qk) * BLOCK_N;
  const size_t btmp1_elems = static_cast<size_t>(BLOCK_N) * d_v;
  const size_t si_elems = static_cast<size_t>(brgemm_h) * BLOCK_N;
  const size_t sdelta_elems = static_cast<size_t>(brgemm_h) * BLOCK_N;
  const size_t vprime_elems = (num_kv_splits == 1) ? static_cast<size_t>(block_h) * d_v : 0;
  const size_t sm_elems = static_cast<size_t>(block_h) * 2;  // s_prime + m_prime

  const size_t off_t_btmp0 = 0;
  const size_t off_t_btmp1 = cpu::align_up_bytes(off_t_btmp0 + btmp0_elems * sizeof(scalar_t), cpu::kWorkspaceAlign);
  const size_t off_t_si = cpu::align_up_bytes(off_t_btmp1 + btmp1_elems * sizeof(scalar_t), cpu::kWorkspaceAlign);
  const size_t off_t_sdelta = cpu::align_up_bytes(off_t_si + si_elems * sizeof(float), cpu::kWorkspaceAlign);
  const size_t off_t_vprime = cpu::align_up_bytes(off_t_sdelta + sdelta_elems * sizeof(scalar_t), cpu::kWorkspaceAlign);
  const size_t off_t_sm = cpu::align_up_bytes(off_t_vprime + vprime_elems * sizeof(float), cpu::kWorkspaceAlign);
  const size_t thread_scratch_bytes = cpu::align_up_bytes(off_t_sm + sm_elems * sizeof(float), cpu::kWorkspaceAlign);

  cpu::Workspace ws;
  const size_t off_scratch = ws.reserve_bytes(static_cast<size_t>(num_threads) * thread_scratch_bytes);

  size_t off_part_v = 0;
  size_t off_part_m = 0;
  size_t off_part_s = 0;
  if (num_kv_splits > 1) {
    // Layout part_v as [T, h_blocks, num_kv_splits, block_h, d_v] so Phase 1 writes directly without memcpy.
    const int64_t total_partial_slots = num_tokens * h_blocks * num_kv_splits * block_h;
    off_part_v = ws.reserve<float>(total_partial_slots * d_v);
    off_part_m = ws.reserve<float>(total_partial_slots);
    off_part_s = ws.reserve<float>(total_partial_slots);
  }
  ws.allocate();

  char* __restrict__ scratch_base = ws.ptr<char>(off_scratch);

  if (num_kv_splits == 1) {
    // 1-Stage Direct Path (prefill / saturated batch)
    parallel_for(base_tasks, [&](int64_t begin, int64_t end) {
      const int tid = get_thread_num();
      char* __restrict__ t_buf = scratch_base + static_cast<size_t>(tid) * thread_scratch_bytes;
      scalar_t* __restrict__ Btmp0 = reinterpret_cast<scalar_t*>(t_buf + off_t_btmp0);
      scalar_t* __restrict__ Btmp1 = reinterpret_cast<scalar_t*>(t_buf + off_t_btmp1);
      float* __restrict__ s_i = reinterpret_cast<float*>(t_buf + off_t_si);
      scalar_t* __restrict__ s_delta2 = reinterpret_cast<scalar_t*>(t_buf + off_t_sdelta);
      float* __restrict__ v_prime = reinterpret_cast<float*>(t_buf + off_t_vprime);
      float* __restrict__ s_prime = reinterpret_cast<float*>(t_buf + off_t_sm);
      float* __restrict__ m_prime = s_prime + block_h;

      int64_t t{0}, hb{0};
      data_index_init(begin, t, num_tokens, hb, h_blocks);
      for (int64_t i = begin; i < end; ++i) {
        const int h_start = static_cast<int>(hb * block_h);
        const int h_size = static_cast<int>(std::min(block_h, num_heads - h_start));

        int kv_end = static_cast<int>(topk);
        if (topk_length != nullptr) {
          kv_end = std::clamp(topk_length[t], 0, static_cast<int>(topk));
        }

        const scalar_t* __restrict__ q_ptr = q + t * q_strideT + h_start * q_strideH;
        const int32_t* __restrict__ idx_row = indices + t * idx_strideT;

        const bool has_valid = sparse_mla_accumulate_range<scalar_t, packed_t, BLOCK_M, BLOCK_N>(
            q_ptr,
            q_strideH,
            h_size,
            kv,
            kv_strideS,
            max_kv_tokens,
            idx_row,
            0,
            kv_end,
            static_cast<int>(d_qk),
            static_cast<int>(d_v),
            sm_scale,
            Btmp0,
            Btmp1,
            s_i,
            s_delta2,
            v_prime,
            s_prime,
            m_prime);

        for (int h = 0; h < h_size; ++h) {
          const int h_global = h_start + h;
          const int64_t th_idx = t * num_heads + h_global;
          finalize_sparse_mla_head(
              out + th_idx * d_v,
              max_logits[th_idx],
              lse[th_idx],
              v_prime + static_cast<int64_t>(h) * d_v,
              m_prime[h],
              s_prime[h],
              has_valid,
              static_cast<int>(d_v),
              sink_f32,
              sink_bf16,
              h_global);
        }

        data_index_step(t, num_tokens, hb, h_blocks);
      }
      at::native::cpublas::brgemm_release();
    });
    return;
  }

  // 2-Stage Split-KV Path (decode / small batch)
  float* __restrict__ part_v = ws.ptr<float>(off_part_v);
  float* __restrict__ part_m = ws.ptr<float>(off_part_m);
  float* __restrict__ part_s = ws.ptr<float>(off_part_s);

  const int64_t phase1_tasks = base_tasks * num_kv_splits;
  parallel_for(phase1_tasks, [&](int64_t begin, int64_t end) {
    const int tid = get_thread_num();
    char* __restrict__ t_buf = scratch_base + static_cast<size_t>(tid) * thread_scratch_bytes;
    scalar_t* __restrict__ Btmp0 = reinterpret_cast<scalar_t*>(t_buf + off_t_btmp0);
    scalar_t* __restrict__ Btmp1 = reinterpret_cast<scalar_t*>(t_buf + off_t_btmp1);
    float* __restrict__ s_i = reinterpret_cast<float*>(t_buf + off_t_si);
    scalar_t* __restrict__ s_delta2 = reinterpret_cast<scalar_t*>(t_buf + off_t_sdelta);
    float* __restrict__ s_prime = reinterpret_cast<float*>(t_buf + off_t_sm);
    float* __restrict__ m_prime = s_prime + block_h;

    int64_t t{0}, hb{0}, sp{0};
    data_index_init(begin, t, num_tokens, hb, h_blocks, sp, num_kv_splits);
    for (int64_t i = begin; i < end; ++i) {
      const int h_start = static_cast<int>(hb * block_h);
      const int h_size = static_cast<int>(std::min(block_h, num_heads - h_start));

      int kv_total = static_cast<int>(topk);
      if (topk_length != nullptr) {
        kv_total = std::clamp(topk_length[t], 0, static_cast<int>(topk));
      }

      // Evenly partition 64-key blocks across num_kv_splits so no split is starved.
      const int total_blks = div_up(kv_total, kSparseMlaSmallBlockN);
      const int blk_start = static_cast<int>((static_cast<int64_t>(total_blks) * sp) / num_kv_splits);
      const int blk_end = static_cast<int>((static_cast<int64_t>(total_blks) * (sp + 1)) / num_kv_splits);
      const int kv_start = blk_start * kSparseMlaSmallBlockN;
      const int kv_end = std::min(blk_end * kSparseMlaSmallBlockN, kv_total);

      const int64_t slot_base = ((t * h_blocks + hb) * num_kv_splits + sp) * block_h;
      float* __restrict__ v_prime_dst = part_v + slot_base * d_v;

      bool has_valid = false;
      if (kv_start < kv_end) {
        const scalar_t* __restrict__ q_ptr = q + t * q_strideT + h_start * q_strideH;
        const int32_t* __restrict__ idx_row = indices + t * idx_strideT;
        has_valid = sparse_mla_accumulate_range<scalar_t, packed_t, BLOCK_M, BLOCK_N>(
            q_ptr,
            q_strideH,
            h_size,
            kv,
            kv_strideS,
            max_kv_tokens,
            idx_row,
            kv_start,
            kv_end,
            static_cast<int>(d_qk),
            static_cast<int>(d_v),
            sm_scale,
            Btmp0,
            Btmp1,
            s_i,
            s_delta2,
            v_prime_dst,
            s_prime,
            m_prime);
      }

      constexpr float NEG_INF = -std::numeric_limits<float>::infinity();
      for (int h = 0; h < h_size; ++h) {
        const int64_t p_idx = slot_base + h;
        part_m[p_idx] = has_valid ? m_prime[h] : NEG_INF;
        part_s[p_idx] = has_valid ? s_prime[h] : 0.f;
      }

      data_index_step(t, num_tokens, hb, h_blocks, sp, num_kv_splits);
    }
    at::native::cpublas::brgemm_release();
  });

  // Phase 2: Reduce partial (v_prime, m_prime, s_prime) across num_kv_splits per (t, h).
  const int64_t phase2_tasks = num_tokens * num_heads;
  parallel_for(phase2_tasks, [&](int64_t begin, int64_t end) {
    constexpr float NEG_INF = -std::numeric_limits<float>::infinity();
    int64_t t{0}, h{0};
    data_index_init(begin, t, num_tokens, h, num_heads);
    for (int64_t i = begin; i < end; ++i) {
      const int64_t hb = h / block_h;
      const int64_t h_local = h % block_h;
      const int64_t thb_base = (t * h_blocks + hb) * num_kv_splits;

      float m_global = NEG_INF;
      for (int64_t sp = 0; sp < num_kv_splits; ++sp) {
        m_global = std::max(m_global, part_m[(thb_base + sp) * block_h + h_local]);
      }

      const int64_t th_idx = t * num_heads + h;
      if (m_global == NEG_INF) {
        finalize_sparse_mla_head(
            out + th_idx * d_v,
            max_logits[th_idx],
            lse[th_idx],
            nullptr,
            NEG_INF,
            0.f,
            false,
            static_cast<int>(d_v),
            sink_f32,
            sink_bf16,
            static_cast<int>(h));
        data_index_step(t, num_tokens, h, num_heads);
        continue;
      }

      alignas(64) float v_acc[1024];
      std::vector<float> v_acc_heap;
      float* __restrict__ v_buf = v_acc;
      if (d_v > 1024) {
        v_acc_heap.resize(static_cast<size_t>(d_v));
        v_buf = v_acc_heap.data();
      }
      fill_stub(v_buf, 0.f, static_cast<int>(d_v));

      float s_global = 0.f;
      for (int64_t sp = 0; sp < num_kv_splits; ++sp) {
        const int64_t p_idx = (thb_base + sp) * block_h + h_local;
        const float ms = part_m[p_idx];
        const float ss = part_s[p_idx];
        if (ms == NEG_INF || ss == 0.f) {
          continue;
        }
        const float w = std::exp(ms - m_global);
        s_global += ss * w;
        const float* __restrict__ vp = part_v + p_idx * d_v;
        const __m512 vw = _mm512_set1_ps(w);
        int d = 0;
#pragma GCC unroll 4
        for (; d <= d_v - 16; d += 16) {
          _mm512_storeu_ps(v_buf + d, _mm512_fmadd_ps(_mm512_loadu_ps(vp + d), vw, _mm512_loadu_ps(v_buf + d)));
        }
        for (; d < d_v; ++d) {
          v_buf[d] += vp[d] * w;
        }
      }

      finalize_sparse_mla_head(
          out + th_idx * d_v,
          max_logits[th_idx],
          lse[th_idx],
          v_buf,
          m_global,
          s_global,
          true,
          static_cast<int>(d_v),
          sink_f32,
          sink_bf16,
          static_cast<int>(h));

      data_index_step(t, num_tokens, h, num_heads);
    }
  });
}

}  // namespace

// Sparse Absorbed MLA forward (prefill & decode):
//   q           : {T, H, d_qk}, bfloat16 (last-dim contiguous)
//   kv          : {S, 1, dim} or {S, dim} or {num_blocks, block_size, 1, dim},
//                 bfloat16 (dim == d_qk) or packed DSA float8_e4m3fn (dim == d_v + (d_v/128)*4 + (d_qk - d_v)*2)
//   indices     : {T, 1, topk} or {T, topk}, int32 (-1 marks invalid slot)
//   sm_scale    : float softmax scale
//   d_v         : output / V head dimension (256 or 512, multiple of 32, <= d_qk)
//   attn_sink   : optional {H}, float32 or bfloat16
//   topk_length : optional {T}, int32
// Returns: (out {T, H, d_v} bf16, max_logits {T, H} fp32, lse {T, H} fp32 [natural log])
std::tuple<at::Tensor, at::Tensor, at::Tensor> flash_mla_sparse_fwd_cpu(
    const at::Tensor& q,
    const at::Tensor& kv,
    const at::Tensor& indices,
    double sm_scale,
    int64_t d_v,
    const std::optional<at::Tensor>& attn_sink,
    const std::optional<at::Tensor>& topk_length) {
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(q);
  CHECK_DIM(3, q);
  TORCH_CHECK(q.scalar_type() == at::kBFloat16, "flash_mla_sparse_fwd_cpu: q must be bfloat16, got ", q.scalar_type());

  const int64_t num_tokens = q.size(0);
  const int64_t num_heads = q.size(1);
  const int64_t d_qk = q.size(2);
  TORCH_CHECK(
      d_qk > 0 && d_qk % 32 == 0, "flash_mla_sparse_fwd_cpu: d_qk must be a positive multiple of 32, got ", d_qk);
  TORCH_CHECK(
      d_v > 0 && d_v <= d_qk && d_v % 32 == 0,
      "flash_mla_sparse_fwd_cpu: d_v must be a positive multiple of 32 and <= d_qk, got d_v=",
      d_v,
      ", d_qk=",
      d_qk);

  // Validate kv: accept [S, dim], [S, 1, dim], or contiguous [num_blocks, block_size, 1, dim]
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(kv);
  TORCH_CHECK(
      kv.scalar_type() == at::kBFloat16 || kv.scalar_type() == at::kFloat8_e4m3fn,
      "flash_mla_sparse_fwd_cpu: kv must be bfloat16 or float8_e4m3fn, got ",
      kv.scalar_type());
  const bool is_fp8 = (kv.scalar_type() == at::kFloat8_e4m3fn);

  int64_t max_kv_tokens = 0;
  int64_t kv_strideS = 0;
  const int64_t kv_dim = kv.size(-1);
  if (kv.dim() == 2) {
    max_kv_tokens = kv.size(0);
    kv_strideS = kv.stride(0);
  } else if (kv.dim() == 3) {
    CHECK_EQ(kv.size(1), 1);
    max_kv_tokens = kv.size(0);
    kv_strideS = kv.stride(0);
  } else if (kv.dim() == 4) {
    CHECK_EQ(kv.size(2), 1);
    CHECK_CONTIGUOUS(kv);
    max_kv_tokens = kv.size(0) * kv.size(1);
    kv_strideS = kv.stride(1);
  } else {
    TORCH_CHECK(false, "flash_mla_sparse_fwd_cpu: kv must be 2D, 3D, or 4D, got ", kv.dim(), "D");
  }

  if (is_fp8) {
    TORCH_CHECK(
        d_v % kDsaFp8GroupSize == 0,
        "flash_mla_sparse_fwd_cpu: FP8 KV requires d_v to be a multiple of 128, got ",
        d_v);
    const int64_t expected_dim = d_v + (d_v / kDsaFp8GroupSize) * 4 + (d_qk - d_v) * 2;
    TORCH_CHECK(
        kv_dim == expected_dim,
        "flash_mla_sparse_fwd_cpu: packed FP8 kv last dim mismatch, expected ",
        expected_dim,
        ", got ",
        kv_dim);
  } else {
    TORCH_CHECK(kv_dim == d_qk, "flash_mla_sparse_fwd_cpu: BF16 kv last dim must equal d_qk=", d_qk, ", got ", kv_dim);
  }

  // Validate indices: [T, 1, topk] or [T, topk], int32
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(indices);
  TORCH_CHECK(
      indices.scalar_type() == at::kInt,
      "flash_mla_sparse_fwd_cpu: indices must be int32, got ",
      indices.scalar_type());
  int64_t topk = 0;
  int64_t idx_strideT = 0;
  if (indices.dim() == 3) {
    CHECK_EQ(indices.size(0), num_tokens);
    CHECK_EQ(indices.size(1), 1);
    topk = indices.size(2);
    idx_strideT = indices.stride(0);
  } else if (indices.dim() == 2) {
    CHECK_EQ(indices.size(0), num_tokens);
    topk = indices.size(1);
    idx_strideT = indices.stride(0);
  } else {
    TORCH_CHECK(false, "flash_mla_sparse_fwd_cpu: indices must be 2D or 3D, got ", indices.dim(), "D");
  }

  const float* sink_f32 = nullptr;
  const at::BFloat16* sink_bf16 = nullptr;
  if (attn_sink.has_value()) {
    CHECK_INPUT(attn_sink.value());
    CHECK_DIM(1, attn_sink.value());
    CHECK_EQ(attn_sink.value().size(0), num_heads);
    if (attn_sink.value().scalar_type() == at::kFloat) {
      sink_f32 = attn_sink.value().data_ptr<float>();
    } else if (attn_sink.value().scalar_type() == at::kBFloat16) {
      sink_bf16 = attn_sink.value().data_ptr<at::BFloat16>();
    } else {
      TORCH_CHECK(
          false,
          "flash_mla_sparse_fwd_cpu: attn_sink must be float32 or bfloat16, got ",
          attn_sink.value().scalar_type());
    }
  }

  const int32_t* topk_len_ptr = nullptr;
  if (topk_length.has_value()) {
    CHECK_INPUT(topk_length.value());
    CHECK_DIM(1, topk_length.value());
    CHECK_EQ(topk_length.value().size(0), num_tokens);
    TORCH_CHECK(
        topk_length.value().scalar_type() == at::kInt,
        "flash_mla_sparse_fwd_cpu: topk_length must be int32, got ",
        topk_length.value().scalar_type());
    topk_len_ptr = topk_length.value().data_ptr<int32_t>();
  }

  auto out = at::empty({num_tokens, num_heads, d_v}, q.options());
  auto max_logits = at::empty({num_tokens, num_heads}, q.options().dtype(at::kFloat));
  auto lse = at::empty({num_tokens, num_heads}, q.options().dtype(at::kFloat));

  if (num_tokens == 0) {
    return std::make_tuple(out, max_logits, lse);
  }

  if (topk == 0) {
    out.zero_();
    max_logits.fill_(-std::numeric_limits<float>::infinity());
    if (attn_sink.has_value()) {
      auto sink_fp32 = attn_sink.value().to(at::kFloat);
      lse.copy_(sink_fp32.unsqueeze(0).expand({num_tokens, num_heads}));
    } else {
      lse.fill_(-std::numeric_limits<float>::infinity());
    }
    return std::make_tuple(out, max_logits, lse);
  }

  const int64_t q_strideT = q.stride(0);
  const int64_t q_strideH = q.stride(1);

  // Select block_h to maximize KV pack reuse across query heads while saturating threads:
  //   - When num_tokens * max_useful_splits >= num_threads (all prefill & medium batch),
  //     use block_h = num_heads so KV is gathered & VNNI-packed ONLY ONCE per token
  //     (even for H = 128 on DSV3.2, where inner BRGEMMs tile in BLOCK_M-head sub-blocks).
  //   - Otherwise shrink block_h down through {64, 32, 16} to expose enough parallel tasks.
  const int num_threads = at::get_num_threads();

  // When topk_length is provided on small/medium batches, base split heuristics on actual max length.
  int64_t eff_topk = topk;
  if (topk_len_ptr != nullptr && num_tokens <= 4096) {
    int32_t max_len = 0;
    for (int64_t t = 0; t < num_tokens; ++t) {
      max_len = std::max(max_len, topk_len_ptr[t]);
    }
    eff_topk = std::clamp<int64_t>(max_len, 0, topk);
    if (eff_topk == 0) {
      out.zero_();
      max_logits.fill_(-std::numeric_limits<float>::infinity());
      if (attn_sink.has_value()) {
        auto sink_fp32 = attn_sink.value().to(at::kFloat);
        lse.copy_(sink_fp32.unsqueeze(0).expand({num_tokens, num_heads}));
      } else {
        lse.fill_(-std::numeric_limits<float>::infinity());
      }
      return std::make_tuple(out, max_logits, lse);
    }
  }

  const int64_t max_useful_splits = std::min(
      div_up(eff_topk, static_cast<int64_t>(kSparseMlaSmallBlockN)), static_cast<int64_t>(kSparseMlaMaxKvSplits));

  int64_t block_h = num_heads;
  if (num_tokens * max_useful_splits < num_threads && num_heads > 16) {
    if (num_heads > 64 && num_tokens * div_up(num_heads, int64_t{64}) * max_useful_splits >= num_threads) {
      block_h = 64;
    } else if (num_heads > 32 && num_tokens * div_up(num_heads, int64_t{32}) * max_useful_splits >= num_threads) {
      block_h = 32;
    } else {
      block_h = 16;
    }
  }
  const int64_t h_blocks = div_up(num_heads, block_h);
  const int64_t base_tasks = num_tokens * h_blocks;

  int64_t num_kv_splits = 1;
  if (base_tasks < num_threads && eff_topk > kSparseMlaSmallBlockN) {
    num_kv_splits = std::min(div_up(static_cast<int64_t>(num_threads), base_tasks), max_useful_splits);
    if (num_kv_splits < 1) {
      num_kv_splits = 1;
    }
  }
  const int64_t avg_split_len = div_up(eff_topk, num_kv_splits);

#define LAUNCH_FLASH_MLA_KERNEL(BLOCK_M, BLOCK_N)                      \
  do {                                                                 \
    using scalar_t = at::BFloat16;                                     \
    MLA_DISPATCH_KV_TYPES(kv.scalar_type(), [&] {                      \
      flash_mla_sparse_fwd_impl<scalar_t, packed_t, BLOCK_M, BLOCK_N>( \
          out.data_ptr<scalar_t>(),                                    \
          max_logits.data_ptr<float>(),                                \
          lse.data_ptr<float>(),                                       \
          q.data_ptr<scalar_t>(),                                      \
          kv.data_ptr<packed_t>(),                                     \
          indices.data_ptr<int32_t>(),                                 \
          topk_len_ptr,                                                \
          sink_f32,                                                    \
          sink_bf16,                                                   \
          num_tokens,                                                  \
          num_heads,                                                   \
          d_qk,                                                        \
          d_v,                                                         \
          topk,                                                        \
          max_kv_tokens,                                               \
          q_strideT,                                                   \
          q_strideH,                                                   \
          kv_strideS,                                                  \
          idx_strideT,                                                 \
          block_h,                                                     \
          num_kv_splits,                                               \
          static_cast<float>(sm_scale));                               \
    });                                                                \
  } while (0)

  if (avg_split_len >= 384) {
    LAUNCH_FLASH_MLA_KERNEL(64, 512);
  } else if (avg_split_len >= 192) {
    LAUNCH_FLASH_MLA_KERNEL(64, 256);
  } else {
    LAUNCH_FLASH_MLA_KERNEL(64, 64);
  }

#undef LAUNCH_FLASH_MLA_KERNEL

  return std::make_tuple(out, max_logits, lse);
}

namespace {

constexpr int64_t kDequantParallelThreshold = 81920;

inline std::pair<int64_t, int64_t> infer_dsa_dims(int64_t dim_quant, int64_t group_size) {
  for (int64_t dim_rope : {int64_t{0}, int64_t{64}}) {
    const int64_t rem = dim_quant - 2 * dim_rope;
    if (rem <= 0) {
      continue;
    }
    const int64_t scaled_width = rem * group_size;
    if (scaled_width % (group_size + 4) != 0) {
      continue;
    }
    const int64_t dim_nope = scaled_width / (group_size + 4);
    if (dim_nope > 0 && dim_nope % group_size == 0) {
      return {dim_nope, dim_rope};
    }
  }
  TORCH_CHECK(
      false,
      "dequantize_k_cache_paged_dsa_cpu: unsupported packed DSA KV row width ",
      dim_quant,
      " for group_size=",
      group_size);
}

template <typename index_t, typename OffsetFn>
void dequantize_k_cache_paged_dsa_impl(
    at::BFloat16* __restrict__ out,
    const at::Float8_e4m3fn* __restrict__ src,
    const index_t* __restrict__ page_table,
    int64_t num_tokens,
    int64_t max_tokens,
    int64_t dim_nope,
    int64_t dim_rope,
    int64_t dim_quant,
    int64_t group_size,
    OffsetFn&& compute_offset) {
  const int64_t out_dim = dim_nope + dim_rope;
  const int64_t num_tiles = dim_nope / group_size;
  const int64_t rope_byte_off = dim_nope + num_tiles * 4;
  constexpr int64_t kPrefetchDist = 4;

  const int64_t threshold = div_up<int64_t>(kDequantParallelThreshold, out_dim);
  parallel_for(num_tokens, threshold, [&](int64_t begin, int64_t end) {
    for (int64_t t = begin; t < end; ++t) {
      if (t + kPrefetchDist < end) {
        const int64_t pf_tok = static_cast<int64_t>(page_table[t + kPrefetchDist]);
        if (pf_tok >= 0 && pf_tok < max_tokens) {
          const char* pf_ptr = reinterpret_cast<const char*>(src + compute_offset(pf_tok));
          for (int64_t b = 0; b < dim_quant; b += 64) {
            _mm_prefetch(pf_ptr + b, _MM_HINT_T0);
          }
        }
      }

      const int64_t tok = static_cast<int64_t>(page_table[t]);
      TORCH_CHECK(
          tok >= 0 && tok < max_tokens,
          "dequantize_k_cache_paged_dsa_cpu: token index ",
          tok,
          " out of bounds [0, ",
          max_tokens,
          ")");
      const at::Float8_e4m3fn* __restrict__ src_row = src + compute_offset(tok);
      const uint8_t* __restrict__ src_bytes = reinterpret_cast<const uint8_t*>(src_row);
      at::BFloat16* __restrict__ dst_row = out + t * out_dim;

      // Dequantize NoPE per group_size tile via vec_pack.h mm512_load_vec (bit-exact FP8 -> BF16).
      for (int64_t g = 0; g < num_tiles; ++g) {
        float scale = 0.f;
        std::memcpy(&scale, src_bytes + dim_nope + g * 4, sizeof(float));
        const int64_t base = g * group_size;

#pragma GCC unroll 4
        for (int64_t d = 0; d < group_size; d += 32) {
          __m512i out_bf16;
          mm512_load_vec(src_row + base + d, &scale, 0, 0, 32, out_bf16);
          _mm512_storeu_si512(dst_row + base + d, out_bf16);
        }
      }

      // Copy unquantized BF16 RoPE tail directly.
      if (dim_rope > 0) {
        const uint8_t* __restrict__ rope_src = src_bytes + rope_byte_off;
        at::BFloat16* __restrict__ rope_dst = dst_row + dim_nope;
        int64_t r = 0;
        for (; r <= dim_rope - 32; r += 32) {
          _mm512_storeu_si512(rope_dst + r, _mm512_loadu_si512(rope_src + r * 2));
        }
        if (r < dim_rope) {
          std::memcpy(rope_dst + r, rope_src + r * 2, static_cast<size_t>((dim_rope - r) * 2));
        }
      }
    }
  });
}

}  // namespace

// Paged FP8 DSA KV cache dequantization:
//   quant_k_cache          : [S, dim_quant], [S, 1, dim_quant], or [num_blocks, block_size, 1, dim_quant]
//                            float8_e4m3fn (supports non-packed 4D page_stride matching paged_layout)
//   page_table_1_flattened : [num_tokens], int32 or int64
//   group_size             : per-group FP8 scale tile size (default 128, multiple of 32)
// Returns: [num_tokens, 1, dim_nope + dim_rope], bfloat16
at::Tensor dequantize_k_cache_paged_dsa_cpu(
    const at::Tensor& quant_k_cache, const at::Tensor& page_table_1_flattened, int64_t group_size) {
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(quant_k_cache);
  TORCH_CHECK(
      quant_k_cache.scalar_type() == at::kFloat8_e4m3fn,
      "dequantize_k_cache_paged_dsa_cpu: quant_k_cache must be float8_e4m3fn, got ",
      quant_k_cache.scalar_type());
  TORCH_CHECK(
      group_size > 0 && group_size % 32 == 0,
      "dequantize_k_cache_paged_dsa_cpu: group_size must be a positive multiple of 32, got ",
      group_size);

  CHECK_DIM(1, page_table_1_flattened);
  CHECK_CONTIGUOUS(page_table_1_flattened);
  TORCH_CHECK(
      page_table_1_flattened.scalar_type() == at::kInt || page_table_1_flattened.scalar_type() == at::kLong,
      "dequantize_k_cache_paged_dsa_cpu: page_table_1_flattened must be int32 or int64, got ",
      page_table_1_flattened.scalar_type());

  const int64_t dim_quant = quant_k_cache.size(-1);
  const auto [dim_nope, dim_rope] = infer_dsa_dims(dim_quant, group_size);

  int64_t max_tokens = 0;
  int64_t page_size = 1;
  int64_t kv_strideP = 0;
  int64_t kv_strideS = 0;
  bool is_paged = false;

  if (quant_k_cache.dim() == 2) {
    max_tokens = quant_k_cache.size(0);
    kv_strideS = quant_k_cache.stride(0);
  } else if (quant_k_cache.dim() == 3) {
    CHECK_EQ(quant_k_cache.size(1), 1);
    max_tokens = quant_k_cache.size(0);
    kv_strideS = quant_k_cache.stride(0);
  } else if (quant_k_cache.dim() == 4) {
    CHECK_EQ(quant_k_cache.size(2), 1);
    const int64_t num_blocks = quant_k_cache.size(0);
    const int64_t block_size = quant_k_cache.size(1);
    max_tokens = num_blocks * block_size;
    if (block_size == 1) {
      kv_strideS = quant_k_cache.stride(0);
    } else if (quant_k_cache.stride(0) == block_size * quant_k_cache.stride(1)) {
      kv_strideS = quant_k_cache.stride(1);
    } else {
      is_paged = true;
      page_size = block_size;
      kv_strideP = quant_k_cache.stride(0);
      kv_strideS = quant_k_cache.stride(1);
    }
  } else {
    TORCH_CHECK(
        false, "dequantize_k_cache_paged_dsa_cpu: quant_k_cache must be 2D, 3D, or 4D, got ", quant_k_cache.dim(), "D");
  }

  const int64_t num_tokens = page_table_1_flattened.size(0);
  auto output = at::empty({num_tokens, 1, dim_nope + dim_rope}, quant_k_cache.options().dtype(at::kBFloat16));
  if (num_tokens == 0) {
    return output;
  }

  const at::Float8_e4m3fn* src_ptr = quant_k_cache.data_ptr<at::Float8_e4m3fn>();
  at::BFloat16* out_ptr = output.data_ptr<at::BFloat16>();
  const bool is_pow2_page = page_size > 0 && (page_size & (page_size - 1)) == 0;

  AT_DISPATCH_INDEX_TYPES(page_table_1_flattened.scalar_type(), "dequantize_k_cache_paged_dsa_cpu", [&] {
    const index_t* idx_ptr = page_table_1_flattened.data_ptr<index_t>();
    if (!is_paged) {
      dequantize_k_cache_paged_dsa_impl(
          out_ptr,
          src_ptr,
          idx_ptr,
          num_tokens,
          max_tokens,
          dim_nope,
          dim_rope,
          dim_quant,
          group_size,
          [=](int64_t tok) { return tok * kv_strideS; });
    } else if (is_pow2_page) {
      const int page_shift = __builtin_ctzll(static_cast<unsigned long long>(page_size));
      const int64_t page_mask = page_size - 1;
      dequantize_k_cache_paged_dsa_impl(
          out_ptr,
          src_ptr,
          idx_ptr,
          num_tokens,
          max_tokens,
          dim_nope,
          dim_rope,
          dim_quant,
          group_size,
          [=](int64_t tok) { return (tok >> page_shift) * kv_strideP + (tok & page_mask) * kv_strideS; });
    } else {
      dequantize_k_cache_paged_dsa_impl(
          out_ptr,
          src_ptr,
          idx_ptr,
          num_tokens,
          max_tokens,
          dim_nope,
          dim_rope,
          dim_quant,
          group_size,
          [=](int64_t tok) { return (tok / page_size) * kv_strideP + (tok % page_size) * kv_strideS; });
    }
  });

  return output;
}

#else

std::tuple<at::Tensor, at::Tensor, at::Tensor> flash_mla_sparse_fwd_cpu(
    const at::Tensor&,
    const at::Tensor&,
    const at::Tensor&,
    double,
    int64_t,
    const std::optional<at::Tensor>&,
    const std::optional<at::Tensor>&) {
  TORCH_CHECK(false, "flash_mla_sparse_fwd_cpu: requires CPU_CAPABILITY_AVX512!");
}

at::Tensor dequantize_k_cache_paged_dsa_cpu(const at::Tensor&, const at::Tensor&, int64_t) {
  TORCH_CHECK(false, "dequantize_k_cache_paged_dsa_cpu: requires CPU_CAPABILITY_AVX512!");
}

#endif
