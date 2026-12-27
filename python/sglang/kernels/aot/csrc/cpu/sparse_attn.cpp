#include <ATen/native/CPUBlas.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include "common.h"
#include "kv_quant.h"
#include "vec.h"
#include "workspace.h"

namespace {

using namespace sglang_cpu;

constexpr int64_t kBlockN = 32;   // KV tokens per AMX tile (2 x 16)
constexpr int64_t kHeadTile = 16; // Query heads per AMX tile

struct SlotRef {
  int64_t slot;
  uint8_t is_extra;
};

#if defined(CPU_CAPABILITY_AVX512) && defined(__AVX512BF16__)

// Dequantize one 32-element BF16 chunk (d0 = kb * 32) from a BF16, MXFP8, or V41_FP4 cache row.
inline __m512i load_kv_chunk32_bf16(
    const uint8_t* __restrict__ cache_base,
    int64_t page_bytes,
    int64_t page_size,
    const PagedKVAddr* addr,  // nullptr => contiguous BF16 [rows, D]
    int64_t slot,
    int64_t kb,
    int64_t D) {
  if (addr == nullptr) {
    const auto* bf_base = reinterpret_cast<const at::BFloat16*>(cache_base);
    return _mm512_loadu_si512(reinterpret_cast<const void*>(bf_base + slot * D + kb * 32));
  }
  const int64_t page = slot / page_size;
  const int64_t off = slot % page_size;
  const uint8_t* page_ptr = cache_base + page * page_bytes;
  const uint8_t* data_row = page_ptr + off * addr->data_stride;
  const uint8_t* scale_row = page_ptr + addr->scale_base + off * addr->scale_stride;
  if (addr->is_fp4) {
    return dequant_v41_fp4_32_to_bf16_avx512(data_row + kb * 16, scale_row[2 * kb], scale_row[2 * kb + 1]);
  }
  return dequant_mxfp8_32_to_bf16_avx512(data_row + kb * 32, scale_row[kb]);
}

inline void prefetch_kv_row(
    const uint8_t* __restrict__ cache_base,
    int64_t page_bytes,
    int64_t page_size,
    const PagedKVAddr* addr,
    int64_t slot,
    int64_t D) {
  if (addr == nullptr) {
    const char* p = reinterpret_cast<const char*>(cache_base) + slot * D * 2;
    for (int64_t off = 0; off < D * 2; off += 64) _mm_prefetch(p + off, _MM_HINT_T0);
    return;
  }
  const int64_t page = slot / page_size;
  const int64_t off = slot % page_size;
  const char* page_ptr = reinterpret_cast<const char*>(cache_base + page * page_bytes);
  const char* data_row = page_ptr + off * addr->data_stride;
  const int64_t total_bytes = addr->is_interleaved ? (addr->data_bytes + addr->scale_bytes) : addr->data_bytes;
  for (int64_t b = 0; b < total_bytes; b += 64) _mm_prefetch(data_row + b, _MM_HINT_T0);
  if (!addr->is_interleaved) {
    _mm_prefetch(page_ptr + addr->scale_base + off * addr->scale_stride, _MM_HINT_T0);
  }
}

// Load up to 32 KV tokens (bn <= 32, D multiple of 32), dequantize in registers, and pack BOTH:
//   K_vnni: [D / 2, kBlockN, 2] BF16 (for Q @ K^T brgemm with ldb = kBlockN)
//   V_vnni: [kBlockN / 2, D, 2] BF16 (for P @ V   brgemm with ldb = D)
inline void pack_kv_tile_amx(
    at::BFloat16* __restrict__ K_vnni,
    at::BFloat16* __restrict__ V_vnni,
    const SlotRef* __restrict__ slots,
    int64_t bn,
    int64_t D,
    const uint8_t* __restrict__ swa_base,
    int64_t swa_page_bytes,
    int64_t swa_page_size,
    const PagedKVAddr* swa_addr,
    const uint8_t* __restrict__ extra_base,
    int64_t extra_page_bytes,
    int64_t extra_page_size,
    const PagedKVAddr* extra_addr) {
  const int64_t KB = D / 32;
  const int64_t NB16 = (bn + 15) / 16;  // 1 or 2 sub-tiles of 16 tokens

  for (int64_t nb = 0; nb < 2; ++nb) {
    const int64_t n_start = nb * 16;
    const int64_t n_valid = std::clamp<int64_t>(bn - n_start, 0, 16);
    if (n_valid == 0) {
      // Zero-fill unused second 16-token half of K_vnni (V_vnni only read up to padded_bn)
      for (int64_t k2 = 0; k2 < D / 2; ++k2) {
        _mm512_storeu_si512(K_vnni + k2 * kBlockN * 2 + n_start * 2, _mm512_setzero_si512());
      }
      continue;
    }

    for (int64_t kb = 0; kb < KB; ++kb) {
      __m512i v[16];
      for (int64_t n = 0; n < n_valid; ++n) {
        const SlotRef sr = slots[n_start + n];
        if (sr.is_extra) {
          v[n] = load_kv_chunk32_bf16(extra_base, extra_page_bytes, extra_page_size, extra_addr, sr.slot, kb, D);
        } else {
          v[n] = load_kv_chunk32_bf16(swa_base, swa_page_bytes, swa_page_size, swa_addr, sr.slot, kb, D);
        }
      }
      for (int64_t n = n_valid; n < 16; ++n) {
        v[n] = _mm512_setzero_si512();
      }

      // Pack V_vnni: pairs of rows (2, 32) -> (32, 2)
      const int64_t n_pairs = (n_valid + 1) >> 1;
      for (int64_t p = 0; p < n_pairs; ++p) {
        auto [d0, d1] = transpose_2x32_16bit(v[2 * p], v[2 * p + 1]);
        at::BFloat16* v_dst = V_vnni + ((n_start >> 1) + p) * D * 2 + kb * 32 * 2;
        _mm512_storeu_si512(v_dst, d0);
        _mm512_storeu_si512(v_dst + 32, d1);
      }

      // Pack K_vnni: 16x16 transpose of 32-bit BF16 pairs -> [16, 16, 2]
      transpose_16x16_32bit(v);
      at::BFloat16* k_dst_base = K_vnni + (kb * 16) * kBlockN * 2 + n_start * 2;
      for (int64_t k = 0; k < 16; ++k) {
        _mm512_storeu_si512(k_dst_base + k * kBlockN * 2, v[k]);
      }
    }
  }
  UNUSED(NB16);
}

// Compute attention over a slice [slot_begin, slot_end) for one (t, h_tile) into (O_acc, m_arr, l_arr).
inline void run_amx_kv_slice(
    float* __restrict__ O_acc,     // [bh, D]
    float* __restrict__ m_arr,     // [bh]
    float* __restrict__ l_arr,     // [bh]
    const at::BFloat16* __restrict__ q_tile,  // [bh, D]
    const SlotRef* __restrict__ valid_slots,
    int64_t slot_begin,
    int64_t slot_end,
    int64_t bh,
    int64_t D,
    float sm_scale,
    const uint8_t* __restrict__ swa_base,
    int64_t swa_page_bytes,
    int64_t swa_page_size,
    const PagedKVAddr* swa_addr,
    const uint8_t* __restrict__ extra_base,
    int64_t extra_page_bytes,
    int64_t extra_page_size,
    const PagedKVAddr* extra_addr,
    at::BFloat16* __restrict__ K_vnni,
    at::BFloat16* __restrict__ V_vnni,
    float* __restrict__ S_buf,
    at::BFloat16* __restrict__ P_bf16) {
  using fVec = at::vec::Vectorized<float>;
  const __m512 scale_v = _mm512_set1_ps(sm_scale);
  const __m512 neg_inf_v = _mm512_set1_ps(-std::numeric_limits<float>::infinity());

  for (int64_t pos = slot_begin; pos < slot_end; pos += kBlockN) {
    const int64_t bn = std::min<int64_t>(kBlockN, slot_end - pos);

    // Prefetch next tile's KV rows
    if (pos + kBlockN < slot_end) {
      const int64_t pf_end = std::min<int64_t>(pos + 2 * kBlockN, slot_end);
      for (int64_t p = pos + kBlockN; p < pf_end; ++p) {
        const SlotRef sr = valid_slots[p];
        if (sr.is_extra) {
          prefetch_kv_row(extra_base, extra_page_bytes, extra_page_size, extra_addr, sr.slot, D);
        } else {
          prefetch_kv_row(swa_base, swa_page_bytes, swa_page_size, swa_addr, sr.slot, D);
        }
      }
    }

    pack_kv_tile_amx(
        K_vnni,
        V_vnni,
        valid_slots + pos,
        bn,
        D,
        swa_base,
        swa_page_bytes,
        swa_page_size,
        swa_addr,
        extra_base,
        extra_page_bytes,
        extra_page_size,
        extra_addr);

    // 1. AMX Q @ K^T -> S_buf [bh, kBlockN] float32
    at::native::cpublas::brgemm(
        /* M     */ bh,
        /* N     */ kBlockN,
        /* K     */ D,
        /* lda   */ D,
        /* ldb   */ kBlockN,
        /* ldc   */ kBlockN,
        /* add_C */ false,
        /* A     */ q_tile,
        /* B     */ K_vnni,
        /* C     */ S_buf);

    // 2. Vectorized block online softmax over bn scores per head
    const __mmask16 mask0 = (bn >= 16) ? static_cast<__mmask16>(0xFFFF) : static_cast<__mmask16>((1u << bn) - 1u);
    const __mmask16 mask1 = (bn <= 16) ? static_cast<__mmask16>(0)
                                       : ((bn >= 32) ? static_cast<__mmask16>(0xFFFF)
                                                     : static_cast<__mmask16>((1u << (bn - 16)) - 1u));

    for (int64_t hh = 0; hh < bh; ++hh) {
      float* s_row = S_buf + hh * kBlockN;
      __m512 s0 = _mm512_mask_mov_ps(neg_inf_v, mask0, _mm512_mul_ps(_mm512_load_ps(s_row), scale_v));
      __m512 s1 = _mm512_mask_mov_ps(neg_inf_v, mask1, _mm512_mul_ps(_mm512_load_ps(s_row + 16), scale_v));

      const float tile_max = _mm512_reduce_max_ps(_mm512_max_ps(s0, s1));
      const float m_prev = m_arr[hh];
      const float m_new = std::max(m_prev, tile_max);
      const float alpha = (m_prev == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(m_prev - m_new);

      const fVec m_new_v(m_new);
      __m512 p0 = _mm512_maskz_mov_ps(mask0, __m512((fVec(s0) - m_new_v).exp_u20()));
      __m512 p1 = _mm512_maskz_mov_ps(mask1, __m512((fVec(s1) - m_new_v).exp_u20()));

      const float tile_sum = _mm512_reduce_add_ps(_mm512_add_ps(p0, p1));
      l_arr[hh] = l_arr[hh] * alpha + tile_sum;
      m_arr[hh] = m_new;

      // Convert P [32] to BF16 for AMX P @ V
      __m512bh p_bf = _mm512_cvtne2ps_pbh(p1, p0);
      _mm512_store_si512(reinterpret_cast<__m512i*>(P_bf16 + hh * kBlockN), (__m512i)p_bf);

      // Rescale O_acc[hh, 0..D-1] *= alpha once per 32-token tile
      if (alpha != 1.0f) {
        float* o_row = O_acc + hh * D;
        if (alpha == 0.0f) {
          std::memset(o_row, 0, static_cast<size_t>(D) * sizeof(float));
        } else {
          const __m512 alpha_v = _mm512_set1_ps(alpha);
          for (int64_t d = 0; d < D; d += 16) {
            _mm512_store_ps(o_row + d, _mm512_mul_ps(_mm512_load_ps(o_row + d), alpha_v));
          }
        }
      }
    }

    // 3. AMX O_acc += P_bf16 @ V_vnni
    const int64_t padded_bn = ((bn + 1) >> 1) << 1;
    at::native::cpublas::brgemm(
        /* M     */ bh,
        /* N     */ D,
        /* K     */ padded_bn,
        /* lda   */ kBlockN,
        /* ldb   */ D,
        /* ldc   */ D,
        /* add_C */ true,
        /* A     */ P_bf16,
        /* B     */ V_vnni,
        /* C     */ O_acc);
  }
}

void sparse_attention_amx_bf16(
    at::BFloat16* __restrict__ out_ptr,
    const at::BFloat16* __restrict__ q_ptr,
    const uint8_t* __restrict__ swa_base,
    int64_t swa_rows,
    int64_t swa_page_bytes,
    int64_t swa_page_size,
    const PagedKVAddr* swa_addr,
    const uint8_t* __restrict__ extra_base,
    int64_t extra_rows,
    int64_t extra_page_bytes,
    int64_t extra_page_size,
    const PagedKVAddr* extra_addr,
    const int64_t* __restrict__ swa_slot_ptr,
    const int64_t* __restrict__ extra_slot_ptr,
    const float* __restrict__ sink_ptr,
    int64_t T,
    int64_t H,
    int64_t D,
    int64_t W,
    int64_t K_sp,
    float sm_scale) {
  using fVec = at::vec::Vectorized<float>;
  const int64_t num_h_tiles = (H + kHeadTile - 1) / kHeadTile;
  const int64_t num_threads = std::max<int64_t>(1, at::get_num_threads());
  const int64_t swa_max_slots = (swa_addr != nullptr) ? (swa_rows * swa_page_size) : swa_rows;
  const int64_t extra_max_slots = (extra_addr != nullptr) ? (extra_rows * extra_page_size) : extra_rows;

  // Compact valid slots per token once up front (small: <= T * (W + K_sp))
  const int64_t max_per_tok = W + K_sp;
  constexpr int64_t kStackSlots = 1024;
  SlotRef compact_stack[kStackSlots];
  int64_t valid_stack[16];
  cpu::Workspace meta_ws;
  const bool heap_compact = (T * max_per_tok > kStackSlots);
  const bool heap_valid = (T > 16);
  size_t off_compact = 0, off_valid = 0;
  if (heap_compact) {
    off_compact = meta_ws.reserve<SlotRef>(T * max_per_tok);
  }
  if (heap_valid) {
    off_valid = meta_ws.reserve<int64_t>(T);
  }
  if (heap_compact || heap_valid) {
    meta_ws.allocate();
  }
  SlotRef* compact_ptr = heap_compact ? meta_ws.ptr<SlotRef>(off_compact) : compact_stack;
  int64_t* valid_counts = heap_valid ? meta_ws.ptr<int64_t>(off_valid) : valid_stack;
  int64_t max_valid = 0;

  if (T <= 4) {
    for (int64_t t = 0; t < T; ++t) {
      SlotRef* dst = compact_ptr + t * max_per_tok;
      int64_t cnt = 0;
      const int64_t* s_row = swa_slot_ptr + t * W;
      for (int64_t j = 0; j < W; ++j) {
        const int64_t slot = s_row[j];
        if (slot >= 0 && slot < swa_max_slots) {
          dst[cnt++] = {slot, 0};
        }
      }
      const int64_t* e_row = extra_slot_ptr + t * K_sp;
      for (int64_t j = 0; j < K_sp; ++j) {
        const int64_t slot = e_row[j];
        if (slot >= 0 && slot < extra_max_slots) {
          dst[cnt++] = {slot, 1};
        }
      }
      valid_counts[t] = cnt;
      max_valid = std::max(max_valid, cnt);
    }
  } else {
    at::parallel_for(0, T, 0, [&](int64_t begin, int64_t end) {
      for (int64_t t = begin; t < end; ++t) {
        SlotRef* dst = compact_ptr + t * max_per_tok;
        int64_t cnt = 0;
        const int64_t* s_row = swa_slot_ptr + t * W;
        for (int64_t j = 0; j < W; ++j) {
          const int64_t slot = s_row[j];
          if (slot >= 0 && slot < swa_max_slots) {
            dst[cnt++] = {slot, 0};
          }
        }
        const int64_t* e_row = extra_slot_ptr + t * K_sp;
        for (int64_t j = 0; j < K_sp; ++j) {
          const int64_t slot = e_row[j];
          if (slot >= 0 && slot < extra_max_slots) {
            dst[cnt++] = {slot, 1};
          }
        }
        valid_counts[t] = cnt;
      }
    });
    for (int64_t t = 0; t < T; ++t) {
      max_valid = std::max(max_valid, valid_counts[t]);
    }
  }

  // Decide Split-KV factor when T * num_h_tiles < num_threads (decode / small batch)
  int64_t num_splits = 1;
  const int64_t base_tasks = T * num_h_tiles;
  if (base_tasks < num_threads && max_valid > kBlockN) {
    const int64_t desired = (num_threads + base_tasks - 1) / base_tasks;
    const int64_t max_useful = (max_valid + kBlockN - 1) / kBlockN;
    num_splits = std::max<int64_t>(1, std::min(desired, max_useful));
  }

  if (num_splits == 1) {
    cpu::Workspace tile_ws;
    const int64_t kv_elems_per_thread = D * kBlockN * 2;
    size_t off_o = 0, off_kv = 0;
    if (D > 512) {
      off_o = tile_ws.reserve<float>(num_threads * kHeadTile * D);
      off_kv = tile_ws.reserve<at::BFloat16>(num_threads * kv_elems_per_thread);
      tile_ws.allocate();
    }
    float* O_ws_ptr = (D > 512) ? tile_ws.ptr<float>(off_o) : nullptr;
    at::BFloat16* KV_ws_ptr = (D > 512) ? tile_ws.ptr<at::BFloat16>(off_kv) : nullptr;
    at::parallel_for(0, base_tasks, 1, [&](int64_t begin, int64_t end) {
      alignas(64) float O_stack[kHeadTile * 512];
      alignas(64) at::BFloat16 K_stack[256 * kBlockN * 2];
      alignas(64) at::BFloat16 V_stack[(kBlockN / 2) * 512 * 2];
      float* O_acc = O_stack;
      at::BFloat16* K_vnni = K_stack;
      at::BFloat16* V_vnni = V_stack;
      if (D > 512) {
        const int tid = at::get_thread_num();
        O_acc = O_ws_ptr + tid * (kHeadTile * D);
        K_vnni = KV_ws_ptr + tid * kv_elems_per_thread;
        V_vnni = K_vnni + D * kBlockN;
      }
      alignas(64) float S_buf[kHeadTile * kBlockN];
      alignas(64) at::BFloat16 P_bf16[kHeadTile * kBlockN];
      float m_arr[kHeadTile];
      float l_arr[kHeadTile];

      for (int64_t task = begin; task < end; ++task) {
        const int64_t t = task / num_h_tiles;
        const int64_t h0 = (task % num_h_tiles) * kHeadTile;
        const int64_t bh = std::min(kHeadTile, H - h0);

        std::memset(O_acc, 0, static_cast<size_t>(bh * D) * sizeof(float));
        for (int64_t hh = 0; hh < bh; ++hh) {
          const float s_init = sink_ptr[h0 + hh];
          if (std::isfinite(s_init)) {
            m_arr[hh] = s_init;
            l_arr[hh] = 1.0f;
          } else {
            m_arr[hh] = -std::numeric_limits<float>::infinity();
            l_arr[hh] = 0.0f;
          }
        }

        const int64_t cnt = valid_counts[t];
        if (cnt > 0) {
          run_amx_kv_slice(
              O_acc,
              m_arr,
              l_arr,
              q_ptr + (t * H + h0) * D,
              compact_ptr + t * max_per_tok,
              0,
              cnt,
              bh,
              D,
              sm_scale,
              swa_base,
              swa_page_bytes,
              swa_page_size,
              swa_addr,
              extra_base,
              extra_page_bytes,
              extra_page_size,
              extra_addr,
              K_vnni,
              V_vnni,
              S_buf,
              P_bf16);
        }

        for (int64_t hh = 0; hh < bh; ++hh) {
          const float denom = l_arr[hh];
          const float inv_l = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
          const fVec inv_v(inv_l);
          const float* o_src = O_acc + hh * D;
          at::BFloat16* o_dst = out_ptr + (t * H + h0 + hh) * D;
          for (int64_t d = 0; d < D; d += 32) {
            store_float_vec2(o_dst + d, fVec::loadu(o_src + d) * inv_v, fVec::loadu(o_src + d + 16) * inv_v);
          }
        }
      }
      at::native::cpublas::brgemm_release();
    });
    return;
  }

  // Split-KV FlashDecoding path: parallel over [T, num_h_tiles, num_splits].
  // Allocate split_O uninitialized (each active split zeroes and writes directly into its slice).
  const int64_t ml_total = T * num_splits * H;
  constexpr int64_t kStackML = 2048;
  float split_m_stack[kStackML];
  float split_l_stack[kStackML];
  const int64_t kv_elems_per_thread = D * kBlockN * 2;
  cpu::Workspace split_ws;
  size_t off_kv = 0, off_acc = 0, off_ml = 0;
  if (D > 512) {
    off_kv = split_ws.reserve<at::BFloat16>(num_threads * kv_elems_per_thread);
    off_acc = split_ws.reserve<float>(num_threads * D);
  }
  const size_t off_split_o = split_ws.reserve<float>(ml_total * D);
  if (ml_total > kStackML) {
    off_ml = split_ws.reserve<float>(2 * ml_total);
  }
  split_ws.allocate();

  float* split_O = split_ws.ptr<float>(off_split_o);
  float* split_m = (ml_total > kStackML) ? split_ws.ptr<float>(off_ml) : split_m_stack;
  float* split_l = (ml_total > kStackML) ? (split_m + ml_total) : split_l_stack;
  at::BFloat16* KV_ws_ptr = (D > 512) ? split_ws.ptr<at::BFloat16>(off_kv) : nullptr;
  float* acc_ws_ptr = (D > 512) ? split_ws.ptr<float>(off_acc) : nullptr;

  const int64_t total_tasks = base_tasks * num_splits;
  at::parallel_for(0, total_tasks, 1, [&](int64_t begin, int64_t end) {
    alignas(64) at::BFloat16 K_stack[256 * kBlockN * 2];
    alignas(64) at::BFloat16 V_stack[(kBlockN / 2) * 512 * 2];
    at::BFloat16* K_vnni = K_stack;
    at::BFloat16* V_vnni = V_stack;
    if (D > 512) {
      K_vnni = KV_ws_ptr + at::get_thread_num() * kv_elems_per_thread;
      V_vnni = K_vnni + D * kBlockN;
    }
    alignas(64) float S_buf[kHeadTile * kBlockN];
    alignas(64) at::BFloat16 P_bf16[kHeadTile * kBlockN];

    for (int64_t task = begin; task < end; ++task) {
      const int64_t sp = task % num_splits;
      const int64_t th = task / num_splits;
      const int64_t t = th / num_h_tiles;
      const int64_t h0 = (th % num_h_tiles) * kHeadTile;
      const int64_t bh = std::min(kHeadTile, H - h0);

      const int64_t base_ml = (t * num_splits + sp) * H + h0;
      const int64_t cnt = valid_counts[t];
      const int64_t chunk = ((cnt + num_splits - 1) / num_splits + kBlockN - 1) / kBlockN * kBlockN;
      const int64_t s_begin = std::min(cnt, sp * chunk);
      const int64_t s_end = std::min(cnt, s_begin + chunk);
      if (s_begin >= s_end) {
        for (int64_t hh = 0; hh < bh; ++hh) {
          split_m[base_ml + hh] = -std::numeric_limits<float>::infinity();
          split_l[base_ml + hh] = 0.0f;
        }
        continue;
      }

      float* dst_o = split_O + base_ml * D;
      std::memset(dst_o, 0, static_cast<size_t>(bh * D) * sizeof(float));

      float m_arr[kHeadTile];
      float l_arr[kHeadTile];
      for (int64_t hh = 0; hh < bh; ++hh) {
        m_arr[hh] = -std::numeric_limits<float>::infinity();
        l_arr[hh] = 0.0f;
      }

      run_amx_kv_slice(
          dst_o,
          m_arr,
          l_arr,
          q_ptr + (t * H + h0) * D,
          compact_ptr + t * max_per_tok,
          s_begin,
          s_end,
          bh,
          D,
          sm_scale,
          swa_base,
          swa_page_bytes,
          swa_page_size,
          swa_addr,
          extra_base,
          extra_page_bytes,
          extra_page_size,
          extra_addr,
          K_vnni,
          V_vnni,
          S_buf,
          P_bf16);

      for (int64_t hh = 0; hh < bh; ++hh) {
        split_m[base_ml + hh] = m_arr[hh];
        split_l[base_ml + hh] = l_arr[hh];
      }
    }
    at::native::cpublas::brgemm_release();
  });

  // Merge splits across [T, H] with attn_sink
  at::parallel_for(0, T * H, 1, [&](int64_t begin, int64_t end) {
    alignas(64) float acc_stack[512];
    float* acc = (D > 512) ? (acc_ws_ptr + at::get_thread_num() * D) : acc_stack;
    for (int64_t idx = begin; idx < end; ++idx) {
      const int64_t t = idx / H;
      const int64_t h = idx % H;

      float m_max = sink_ptr[h];
      if (!std::isfinite(m_max)) {
        m_max = -std::numeric_limits<float>::infinity();
      }
      for (int64_t sp = 0; sp < num_splits; ++sp) {
        const float ms = split_m[(t * num_splits + sp) * H + h];
        if (ms > m_max) m_max = ms;
      }

      std::memset(acc, 0, static_cast<size_t>(D) * sizeof(float));
      float l_tot = std::isfinite(sink_ptr[h]) ? std::exp(sink_ptr[h] - m_max) : 0.0f;

      for (int64_t sp = 0; sp < num_splits; ++sp) {
        const int64_t ml_idx = (t * num_splits + sp) * H + h;
        const float ls = split_l[ml_idx];
        if (ls <= 0.0f) continue;
        const float w = std::exp(split_m[ml_idx] - m_max);
        l_tot += ls * w;
        const __m512 w_v = _mm512_set1_ps(w);
        const float* src = split_O + ml_idx * D;
        for (int64_t d = 0; d < D; d += 16) {
          __m512 a = _mm512_fmadd_ps(_mm512_loadu_ps(src + d), w_v, _mm512_loadu_ps(acc + d));
          _mm512_storeu_ps(acc + d, a);
        }
      }

      const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
      const fVec inv_v(inv_l);
      at::BFloat16* o_dst = out_ptr + idx * D;
      for (int64_t d = 0; d < D; d += 32) {
        store_float_vec2(o_dst + d, fVec::loadu(acc + d) * inv_v, fVec::loadu(acc + d + 16) * inv_v);
      }
    }
  });
}

#endif  // CPU_CAPABILITY_AVX512 && __AVX512BF16__

// Portable fallback for non-AVX512BF16 or FP32/FP16 inputs (also supports quantized uint8 caches).
inline void dequant_row_scalar(
    float* __restrict__ dst,
    const uint8_t* __restrict__ cache_base,
    int64_t page_bytes,
    int64_t page_size,
    const PagedKVAddr& addr,
    int64_t slot) {
  const auto& lut = e4m3_to_f32_lut();
  const int64_t page = slot / page_size;
  const int64_t off = slot % page_size;
  const uint8_t* page_ptr = cache_base + page * page_bytes;
  const uint8_t* data_row = page_ptr + off * addr.data_stride;
  const uint8_t* scale_row = page_ptr + addr.scale_base + off * addr.scale_stride;
  if (addr.is_fp4) {
    for (int64_t g = 0; g < 32; ++g) {
      const float s = lut[scale_row[g]];
      for (int64_t b = 0; b < 8; ++b) {
        const uint8_t byte_v = data_row[g * 8 + b];
        dst[g * 16 + 2 * b] = decode_e2m1_nibble(byte_v) * s;
        dst[g * 16 + 2 * b + 1] = decode_e2m1_nibble(byte_v >> 4) * s;
      }
    }
  } else {
    for (int64_t g = 0; g < 16; ++g) {
      const float s = ue8m0_to_float(scale_row[g]);
      for (int64_t i = 0; i < 32; ++i) {
        dst[g * 32 + i] = lut[data_row[g * 32 + i]] * s;
      }
    }
  }
}

}  // anonymous namespace

at::Tensor sparse_attention_cpu(
    const at::Tensor& q,
    const at::Tensor& swa_cache,
    const at::Tensor& extra_cache,
    const at::Tensor& swa_slots,
    const at::Tensor& extra_slots,
    const at::Tensor& attn_sink,
    double scaling,
    int64_t swa_page_size,
    int64_t swa_layout,
    int64_t extra_page_size,
    int64_t extra_layout) {
  CHECK_INPUT(q);
  CHECK_INPUT(swa_cache);
  CHECK_INPUT(extra_cache);
  TORCH_CHECK(q.dim() == 2 || q.dim() == 3, "q must be 2D or 3D");

  const int64_t H = attn_sink.numel();
  TORCH_CHECK(H > 0, "attn_sink must be non-empty");
  const int64_t T = q.size(0);
  const int64_t D = (q.dim() == 3) ? q.size(2) : (q.size(1) / H);
  if (q.dim() == 3) {
    CHECK_EQ(q.size(1), H);
  } else {
    CHECK_EQ(q.size(1), H * D);
  }

  at::Tensor out = at::empty_like(q);
  if (T == 0) {
    return out;
  }

  const bool is_quant_cache = (swa_page_size > 0);
  if (is_quant_cache) {
    CHECK_EQ(D, 512);
    CHECK_DIM(2, swa_cache);
    CHECK_DIM(2, extra_cache);
    TORCH_CHECK(swa_cache.scalar_type() == at::kByte, "quantized swa_cache must be uint8");
    TORCH_CHECK(extra_cache.scalar_type() == at::kByte, "quantized extra_cache must be uint8");
  } else {
    CHECK_EQ(swa_cache.size(-1), D);
    CHECK_EQ(extra_cache.size(-1), D);
    TORCH_CHECK(swa_cache.scalar_type() == extra_cache.scalar_type(), "cache dtype mismatch");
  }

  CHECK_DIM(2, swa_slots);
  CHECK_DIM(2, extra_slots);
  CHECK_EQ(swa_slots.size(0), T);
  CHECK_EQ(extra_slots.size(0), T);

  at::Tensor swa_idx = (swa_slots.scalar_type() == at::kLong && swa_slots.is_contiguous())
                           ? swa_slots
                           : swa_slots.to(at::kLong).contiguous();
  at::Tensor extra_idx = (extra_slots.scalar_type() == at::kLong && extra_slots.is_contiguous())
                             ? extra_slots
                             : extra_slots.to(at::kLong).contiguous();
  at::Tensor sink_f = (attn_sink.scalar_type() == at::kFloat && attn_sink.is_contiguous())
                          ? attn_sink
                          : attn_sink.to(at::kFloat).contiguous();

  const int64_t W = swa_idx.size(1);
  const int64_t K_sp = extra_idx.size(1);
  const int64_t* swa_slot_ptr = swa_idx.const_data_ptr<int64_t>();
  const int64_t* extra_slot_ptr = extra_idx.const_data_ptr<int64_t>();
  const float* sink_ptr = sink_f.const_data_ptr<float>();
  const float sm_scale = static_cast<float>(scaling);

#if defined(CPU_CAPABILITY_AVX512) && defined(__AVX512BF16__)
  if ((D % 32 == 0) && (is_quant_cache || swa_cache.scalar_type() == at::kBFloat16)) {
    at::Tensor q_bf16 = (q.scalar_type() == at::kBFloat16) ? q : q.to(at::kBFloat16).contiguous();
    at::Tensor out_bf16 = (out.scalar_type() == at::kBFloat16) ? out : at::empty_like(q_bf16);

    PagedKVAddr swa_addr_val{}, extra_addr_val{};
    const PagedKVAddr* swa_addr = nullptr;
    const PagedKVAddr* extra_addr = nullptr;
    if (is_quant_cache) {
      swa_addr_val = PagedKVAddr::from(swa_layout, swa_page_size);
      swa_addr = &swa_addr_val;
      if (extra_page_size > 0 && extra_layout > 0) {
        extra_addr_val = PagedKVAddr::from(extra_layout, extra_page_size);
        extra_addr = &extra_addr_val;
      } else {
        extra_addr = swa_addr;
        extra_page_size = swa_page_size;
      }
    }

    sparse_attention_amx_bf16(
        out_bf16.data_ptr<at::BFloat16>(),
        q_bf16.const_data_ptr<at::BFloat16>(),
        reinterpret_cast<const uint8_t*>(swa_cache.data_ptr()),
        swa_cache.size(0),
        swa_cache.stride(0) * swa_cache.element_size(),
        swa_page_size,
        swa_addr,
        reinterpret_cast<const uint8_t*>(extra_cache.data_ptr()),
        extra_cache.size(0),
        extra_cache.stride(0) * extra_cache.element_size(),
        extra_page_size,
        extra_addr,
        swa_slot_ptr,
        extra_slot_ptr,
        sink_ptr,
        T,
        H,
        D,
        W,
        K_sp,
        sm_scale);
    return (out.scalar_type() == out_bf16.scalar_type()) ? out_bf16 : out_bf16.to(out.scalar_type());
  }
#endif

  // Scalar / generic fallback
  at::Tensor q_f = q.to(at::kFloat).contiguous();
  at::Tensor out_f = at::empty_like(q_f);
  const float* q_ptr = q_f.const_data_ptr<float>();
  float* out_ptr = out_f.data_ptr<float>();
  at::Tensor swa_f, extra_f;
  PagedKVAddr swa_addr_val{}, extra_addr_val{};
  if (is_quant_cache) {
    swa_addr_val = PagedKVAddr::from(swa_layout, swa_page_size);
    extra_addr_val = (extra_page_size > 0 && extra_layout > 0)
                         ? PagedKVAddr::from(extra_layout, extra_page_size)
                         : swa_addr_val;
    if (extra_page_size <= 0) extra_page_size = swa_page_size;
  } else {
    swa_f = swa_cache.to(at::kFloat).contiguous();
    extra_f = extra_cache.to(at::kFloat).contiguous();
  }

  at::Tensor scalar_ws;
  if (D > 512) {
    const int64_t num_threads = std::max<int64_t>(1, at::get_num_threads());
    scalar_ws = at::empty({num_threads, 2 * D}, at::TensorOptions().dtype(at::kFloat));
  }
  at::parallel_for(0, T * H, 1, [&](int64_t begin, int64_t end) {
    alignas(64) float acc_stack[512];
    alignas(64) float kv_stack[512];
    float* acc = acc_stack;
    float* kv_row = kv_stack;
    if (D > 512) {
      acc = scalar_ws.data_ptr<float>() + at::get_thread_num() * (2 * D);
      kv_row = acc + D;
    }
    for (int64_t idx = begin; idx < end; ++idx) {
      const int64_t t = idx / H;
      const int64_t h = idx % H;
      const float* q_row = q_ptr + idx * D;
      std::memset(acc, 0, static_cast<size_t>(D) * sizeof(float));
      float m_val = std::isfinite(sink_ptr[h]) ? sink_ptr[h] : -std::numeric_limits<float>::infinity();
      float l_val = std::isfinite(sink_ptr[h]) ? 1.0f : 0.0f;

      auto run = [&](bool is_extra, const int64_t* slots_row, int64_t num_slots) {
        const int64_t max_slots = is_quant_cache
                                      ? ((is_extra ? extra_cache.size(0) * extra_page_size : swa_cache.size(0) * swa_page_size))
                                      : (is_extra ? extra_f.size(0) : swa_f.size(0));
        for (int64_t j = 0; j < num_slots; ++j) {
          const int64_t slot = slots_row[j];
          if (slot < 0 || slot >= max_slots) continue;
          const float* kv_ptr = nullptr;
          if (is_quant_cache) {
            if (is_extra) {
              dequant_row_scalar(
                  kv_row, extra_cache.const_data_ptr<uint8_t>(), extra_cache.stride(0), extra_page_size, extra_addr_val, slot);
            } else {
              dequant_row_scalar(
                  kv_row, swa_cache.const_data_ptr<uint8_t>(), swa_cache.stride(0), swa_page_size, swa_addr_val, slot);
            }
            kv_ptr = kv_row;
          } else {
            kv_ptr = (is_extra ? extra_f.const_data_ptr<float>() : swa_f.const_data_ptr<float>()) + slot * D;
          }
          float dot = 0.0f;
          for (int64_t d = 0; d < D; ++d) dot += q_row[d] * kv_ptr[d];
          const float score = dot * sm_scale;
          if (score > m_val) {
            const float alpha = std::isinf(m_val) ? 0.0f : std::exp(m_val - score);
            l_val = l_val * alpha + 1.0f;
            m_val = score;
            for (int64_t d = 0; d < D; ++d) acc[d] = acc[d] * alpha + kv_ptr[d];
          } else {
            const float beta = std::exp(score - m_val);
            l_val += beta;
            for (int64_t d = 0; d < D; ++d) acc[d] += beta * kv_ptr[d];
          }
        }
      };
      run(false, swa_slot_ptr + t * W, W);
      if (K_sp > 0) run(true, extra_slot_ptr + t * K_sp, K_sp);
      const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
      for (int64_t d = 0; d < D; ++d) out_ptr[idx * D + d] = acc[d] * inv_l;
    }
  });
  return out_f.to(out.scalar_type());
}

namespace {

#if defined(CPU_CAPABILITY_AVX512) && defined(__AVX512BF16__)
// Pack up to 32 MXFP4 index keys (128 dims = 64B payload + 4B UE8M0 scale = 68B/tok)
// directly into L1-resident K_vnni [64, 32, 2] BF16 for AMX brgemm (ldb = 32).
inline void pack_mxfp4_index_k_tile_amx(
    at::BFloat16* __restrict__ K_vnni,
    const uint8_t* __restrict__ cache_ptr,
    int64_t row_bytes,
    int64_t max_pages,
    int64_t page_size,
    const int64_t* __restrict__ slots,
    int64_t bn) {
  constexpr int64_t kIdxBlockN = 32;
  const int64_t scale_base = page_size * 64;

  for (int64_t nb = 0; nb < 2; ++nb) {
    const int64_t n_start = nb * 16;
    const int64_t n_valid = std::clamp<int64_t>(bn - n_start, 0, 16);
    if (n_valid == 0) {
      for (int64_t k2 = 0; k2 < 64; ++k2) {
        _mm512_storeu_si512(K_vnni + k2 * kIdxBlockN * 2 + n_start * 2, _mm512_setzero_si512());
      }
      continue;
    }

    // Resolve payload & scale pointers once for these <=16 slots
    const uint8_t* pay_ptrs[16];
    const uint8_t* scl_ptrs[16];
    for (int64_t n = 0; n < n_valid; ++n) {
      const int64_t slot = slots[n_start + n];
      if (slot >= 0 && (slot / page_size) < max_pages) {
        const int64_t page = slot / page_size;
        const int64_t off = slot % page_size;
        const uint8_t* page_ptr = cache_ptr + page * row_bytes;
        pay_ptrs[n] = page_ptr + off * 64;
        scl_ptrs[n] = page_ptr + scale_base + off * 4;
      } else {
        pay_ptrs[n] = nullptr;
        scl_ptrs[n] = nullptr;
      }
    }

    // 4 blocks of 32 dims = 128 dims
    for (int64_t kb = 0; kb < 4; ++kb) {
      __m512i v[16];
      for (int64_t n = 0; n < n_valid; ++n) {
        if (pay_ptrs[n] != nullptr) {
          v[n] = dequant_mxfp4_32_to_bf16_avx512(pay_ptrs[n] + kb * 16, scl_ptrs[n][kb]);
        } else {
          v[n] = _mm512_setzero_si512();
        }
      }
      for (int64_t n = n_valid; n < 16; ++n) {
        v[n] = _mm512_setzero_si512();
      }
      transpose_16x16_32bit(v);
      at::BFloat16* k_dst = K_vnni + (kb * 16) * kIdxBlockN * 2 + n_start * 2;
      for (int64_t k = 0; k < 16; ++k) {
        _mm512_storeu_si512(k_dst + k * kIdxBlockN * 2, v[k]);
      }
    }
  }
}

void fp4_indexer_logits_amx_bf16(
    float* __restrict__ out_ptr,
    const at::BFloat16* __restrict__ q_ptr,
    const float* __restrict__ w_ptr,
    const uint8_t* __restrict__ cache_ptr,
    int64_t row_bytes,
    int64_t max_pages,
    const int64_t* __restrict__ slot_ptr,
    int64_t T,
    int64_t H,
    int64_t L,
    int64_t page_size) {
  constexpr int64_t kIdxBlockN = 32;
  constexpr int64_t kIdxBlockT = 16;
  const int64_t TB = (T + kIdxBlockT - 1) / kIdxBlockT;
  const int64_t NB = (L + kIdxBlockN - 1) / kIdxBlockN;

  constexpr int64_t kMaxStackH = 64;
  cpu::Workspace s_ws;
  float* S_ws_ptr = nullptr;
  if (H > kMaxStackH) {
    const int64_t num_threads = std::max<int64_t>(1, at::get_num_threads());
    S_ws_ptr = s_ws.alloc<float>(num_threads * H * kIdxBlockN);
  }
  at::parallel_for(0, TB * NB, 1, [&](int64_t begin, int64_t end) {
    alignas(64) at::BFloat16 K_vnni[64 * kIdxBlockN * 2];  // 8 KB L1-resident
    alignas(64) float S_stack[kMaxStackH * kIdxBlockN];
    float* S_buf = (H > kMaxStackH) ? (S_ws_ptr + at::get_thread_num() * (H * kIdxBlockN)) : S_stack;
    const __m512 zero_v = _mm512_setzero_ps();

    for (int64_t task = begin; task < end; ++task) {
      const int64_t tb = task / NB;
      const int64_t nb = task % NB;
      const int64_t t0 = tb * kIdxBlockT;
      const int64_t t1 = std::min<int64_t>(T, t0 + kIdxBlockT);
      const int64_t n0 = nb * kIdxBlockN;
      const int64_t bn = std::min<int64_t>(kIdxBlockN, L - n0);

      // Prefetch next key chunk's 68B MXFP4 rows
      if (nb + 1 < NB) {
        const int64_t pf_n0 = (nb + 1) * kIdxBlockN;
        const int64_t pf_bn = std::min<int64_t>(kIdxBlockN, L - pf_n0);
        const int64_t scale_base = page_size * 64;
        for (int64_t j = 0; j < pf_bn; ++j) {
          const int64_t s = slot_ptr[pf_n0 + j];
          if (s >= 0 && (s / page_size) < max_pages) {
            const char* p = reinterpret_cast<const char*>(cache_ptr + (s / page_size) * row_bytes);
            _mm_prefetch(p + (s % page_size) * 64, _MM_HINT_T0);
            _mm_prefetch(p + scale_base + (s % page_size) * 4, _MM_HINT_T0);
          }
        }
      }

      // 1. Dequantize + VNNI-pack 32 MXFP4 keys once, reuse across all t in [t0, t1)
      pack_mxfp4_index_k_tile_amx(K_vnni, cache_ptr, row_bytes, max_pages, page_size, slot_ptr + n0, bn);

      const __mmask16 mask0 = (bn >= 16) ? static_cast<__mmask16>(0xFFFF) : static_cast<__mmask16>((1u << bn) - 1u);
      const __mmask16 mask1 = (bn <= 16) ? static_cast<__mmask16>(0)
                                         : ((bn >= 32) ? static_cast<__mmask16>(0xFFFF)
                                                       : static_cast<__mmask16>((1u << (bn - 16)) - 1u));

      for (int64_t t = t0; t < t1; ++t) {
        // 2. AMX brgemm: Q[t] [H, 128] @ K_vnni [64, 32, 2] -> S_buf [H, 32]
        at::native::cpublas::brgemm(
            /* M     */ H,
            /* N     */ kIdxBlockN,
            /* K     */ 128,
            /* lda   */ 128,
            /* ldb   */ kIdxBlockN,
            /* ldc   */ kIdxBlockN,
            /* add_C */ false,
            /* A     */ q_ptr + t * H * 128,
            /* B     */ K_vnni,
            /* C     */ S_buf);

        // 3. Fused AVX512 ReLU + weighted head sum directly from S_buf in L1
        const float* w_row = w_ptr + t * H;
        __m512 acc0 = zero_v;
        __m512 acc1 = zero_v;
        for (int64_t h = 0; h < H; ++h) {
          const __m512 wh = _mm512_set1_ps(w_row[h]);
          const float* s_row = S_buf + h * kIdxBlockN;
          acc0 = _mm512_fmadd_ps(wh, _mm512_max_ps(_mm512_loadu_ps(s_row), zero_v), acc0);
          acc1 = _mm512_fmadd_ps(wh, _mm512_max_ps(_mm512_loadu_ps(s_row + 16), zero_v), acc1);
        }
        float* dst = out_ptr + t * L + n0;
        if (bn == kIdxBlockN) {
          _mm512_storeu_ps(dst, acc0);
          _mm512_storeu_ps(dst + 16, acc1);
        } else {
          _mm512_mask_storeu_ps(dst, mask0, acc0);
          if (bn > 16) {
            _mm512_mask_storeu_ps(dst + 16, mask1, acc1);
          }
        }
      }
    }
    at::native::cpublas::brgemm_release();
  });
}
#endif

}  // anonymous namespace

at::Tensor fp4_indexer_logits_cpu(
    const at::Tensor& q,
    const at::Tensor& weights,
    const at::Tensor& index_k_cache,
    const at::Tensor& slots,
    int64_t page_size) {
  CHECK_INPUT(q);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(index_k_cache);
  CHECK_DIM(3, q);
  CHECK_EQ(q.size(2), 128);
  CHECK_DIM(2, weights);
  CHECK_EQ(weights.size(0), q.size(0));
  CHECK_EQ(weights.size(1), q.size(1));
  CHECK_DIM(2, index_k_cache);
  TORCH_CHECK(index_k_cache.scalar_type() == at::kByte, "index_k_cache must be uint8");
  TORCH_CHECK(page_size > 0, "fp4_indexer_logits_cpu: page_size must be positive");

  const int64_t T = q.size(0);
  const int64_t H = q.size(1);
  at::Tensor slots_i64 = (slots.scalar_type() == at::kLong && slots.is_contiguous())
                             ? slots
                             : slots.to(at::kLong).contiguous();
  const int64_t L = slots_i64.numel();
  at::Tensor out = at::empty({T, L}, q.options().dtype(at::kFloat));
  if (T == 0 || L == 0) {
    return out;
  }

  at::Tensor w_f32 = (weights.scalar_type() == at::kFloat && weights.is_contiguous())
                         ? weights
                         : weights.to(at::kFloat).contiguous();

#if defined(CPU_CAPABILITY_AVX512) && defined(__AVX512BF16__)
  at::Tensor q_bf16 = (q.scalar_type() == at::kBFloat16) ? q : q.to(at::kBFloat16).contiguous();
  fp4_indexer_logits_amx_bf16(
      out.data_ptr<float>(),
      q_bf16.const_data_ptr<at::BFloat16>(),
      w_f32.const_data_ptr<float>(),
      index_k_cache.const_data_ptr<uint8_t>(),
      index_k_cache.stride(0),
      index_k_cache.size(0),
      slots_i64.const_data_ptr<int64_t>(),
      T,
      H,
      L,
      page_size);
  return out;
#else
  at::Tensor q_f32 = q.to(at::kFloat).contiguous();
  const float* q_ptr = q_f32.const_data_ptr<float>();
  const float* w_ptr = w_f32.const_data_ptr<float>();
  const uint8_t* cache_ptr = index_k_cache.const_data_ptr<uint8_t>();
  const int64_t row_bytes = index_k_cache.stride(0);
  const int64_t max_pages = index_k_cache.size(0);
  const int64_t* slot_ptr = slots_i64.const_data_ptr<int64_t>();
  float* out_ptr = out.data_ptr<float>();

  at::parallel_for(0, L, 0, [&](int64_t begin, int64_t end) {
    float k_f32[128];
    for (int64_t j = begin; j < end; ++j) {
      const int64_t slot = slot_ptr[j];
      if (slot < 0 || (slot / page_size) >= max_pages) {
        for (int64_t t = 0; t < T; ++t) out_ptr[t * L + j] = 0.0f;
        continue;
      }
      const uint8_t* page_ptr = cache_ptr + (slot / page_size) * row_bytes;
      const uint8_t* pay = page_ptr + (slot % page_size) * 64;
      const uint8_t* scl = page_ptr + page_size * 64 + (slot % page_size) * 4;
      for (int64_t blk = 0; blk < 4; ++blk) {
        const float s = ue8m0_to_float(scl[blk]);
        for (int64_t b = 0; b < 16; ++b) {
          const uint8_t bv = pay[blk * 16 + b];
          k_f32[blk * 32 + 2 * b] = decode_e2m1_nibble(bv) * s;
          k_f32[blk * 32 + 2 * b + 1] = decode_e2m1_nibble(bv >> 4) * s;
        }
      }
      for (int64_t t = 0; t < T; ++t) {
        float acc = 0.0f;
        for (int64_t h = 0; h < H; ++h) {
          const float* qr = q_ptr + (t * H + h) * 128;
          float dot = 0.0f;
          for (int64_t d = 0; d < 128; ++d) dot += qr[d] * k_f32[d];
          if (dot > 0.0f) acc += w_ptr[t * H + h] * dot;
        }
        out_ptr[t * L + j] = acc;
      }
    }
  });
  return out;
#endif
}


// Vectorized C++ replacement for the per-row Python top-k and two-level candidate-block
// selection loop in the sparse indexer.
std::tuple<at::Tensor, at::Tensor> indexer_select_topk_cpu(
    const at::Tensor& scores,
    const at::Tensor& slots,
    const at::Tensor& lengths,
    int64_t topk,
    const std::optional<at::Tensor>& candidate_blocks,
    int64_t candidate_block_size,
    int64_t candidate_topk_blocks) {
  CHECK_INPUT(scores);
  CHECK_DIM(2, scores);
  TORCH_CHECK(scores.scalar_type() == at::kFloat, "indexer_select_topk_cpu: scores must be float32");
  CHECK_DIM(1, slots);
  CHECK_DIM(1, lengths);

  const int64_t T = scores.size(0);
  const int64_t L = scores.size(1);
  CHECK_EQ(slots.size(0), L);
  CHECK_EQ(lengths.size(0), T);
  TORCH_CHECK(topk >= 0, "indexer_select_topk_cpu: topk must be non-negative");
  const bool publish = (candidate_topk_blocks > 0);
  TORCH_CHECK(
      (!publish && !candidate_blocks.has_value()) || candidate_block_size > 0,
      "indexer_select_topk_cpu: candidate_block_size must be positive");

  at::Tensor slots_i64 = (slots.scalar_type() == at::kLong && slots.is_contiguous())
                             ? slots
                             : slots.to(at::kLong).contiguous();
  at::Tensor lengths_i64 = (lengths.scalar_type() == at::kLong && lengths.is_contiguous())
                               ? lengths
                               : lengths.to(at::kLong).contiguous();

  at::Tensor selected = at::full({T, topk}, -1, scores.options().dtype(at::kLong));
  at::Tensor published = publish ? at::full({T, candidate_topk_blocks}, -1, scores.options().dtype(at::kInt))
                                 : at::empty({0, 0}, scores.options().dtype(at::kInt));
  if (T == 0 || L == 0) {
    return std::make_tuple(selected, published);
  }

  at::Tensor cand_i32;
  const int32_t* cand_ptr = nullptr;
  int64_t cand_k = 0;
  if (candidate_blocks.has_value()) {
    const auto& cb = candidate_blocks.value();
    CHECK_DIM(2, cb);
    CHECK_EQ(cb.size(0), T);
    cand_i32 = (cb.scalar_type() == at::kInt && cb.is_contiguous()) ? cb : cb.to(at::kInt).contiguous();
    cand_ptr = cand_i32.const_data_ptr<int32_t>();
    cand_k = cand_i32.size(1);
  }

  const float* scores_ptr = scores.const_data_ptr<float>();
  const int64_t* slots_ptr = slots_i64.const_data_ptr<int64_t>();
  const int64_t* lengths_ptr = lengths_i64.const_data_ptr<int64_t>();
  int64_t* sel_ptr = selected.data_ptr<int64_t>();
  int32_t* pub_ptr = publish ? published.data_ptr<int32_t>() : nullptr;

  using ScoreSlot = std::pair<float, int64_t>;
  using ScoreBlk = std::pair<float, int32_t>;
  constexpr int64_t kMaxStackItems = 2048;
  constexpr int64_t kMaxStackBlks = 256;
  const int64_t max_blocks = publish ? ((L + candidate_block_size - 1) / candidate_block_size) : 0;
  const int64_t num_threads = std::max<int64_t>(1, at::get_num_threads());
  cpu::Workspace sel_ws;
  size_t off_items = 0, off_blks = 0;
  if (L > kMaxStackItems) {
    off_items = sel_ws.reserve<ScoreSlot>(num_threads * L);
  }
  if (max_blocks > kMaxStackBlks) {
    off_blks = sel_ws.reserve<ScoreBlk>(num_threads * max_blocks);
  }
  if (L > kMaxStackItems || max_blocks > kMaxStackBlks) {
    sel_ws.allocate();
  }
  ScoreSlot* items_ws_ptr = (L > kMaxStackItems) ? sel_ws.ptr<ScoreSlot>(off_items) : nullptr;
  ScoreBlk* blks_ws_ptr = (max_blocks > kMaxStackBlks) ? sel_ws.ptr<ScoreBlk>(off_blks) : nullptr;

  at::parallel_for(0, T, 1, [&](int64_t begin, int64_t end) {
    alignas(64) ScoreSlot items_stack[kMaxStackItems];
    alignas(64) ScoreBlk blk_stack[kMaxStackBlks];
    const int tid = at::get_thread_num();
    ScoreSlot* items = (L > kMaxStackItems) ? (items_ws_ptr + tid * L) : items_stack;
    ScoreBlk* blk_items = (max_blocks > kMaxStackBlks) ? (blks_ws_ptr + tid * max_blocks) : blk_stack;

    for (int64_t t = begin; t < end; ++t) {
      const int64_t len = std::min<int64_t>(lengths_ptr[t], L);
      if (len <= 0) {
        continue;
      }
      const float* s_row = scores_ptr + t * L;

      // 1. Candidate source: block-amax + always keep newest block (last_blk -> +inf)
      if (publish) {
        const int64_t bs = candidate_block_size;
        const int64_t num_blocks = (len + bs - 1) / bs;
        const int64_t last_blk = (len - 1) / bs;
        for (int64_t b = 0; b < num_blocks; ++b) {
          float bmax = -std::numeric_limits<float>::infinity();
          if (b == last_blk) {
            bmax = std::numeric_limits<float>::infinity();
          } else {
            const int64_t p0 = b * bs;
            const int64_t p1 = std::min<int64_t>(len, p0 + bs);
            for (int64_t p = p0; p < p1; ++p) {
              const float v = s_row[p];
              if (v > bmax) bmax = v;
            }
          }
          blk_items[b] = {bmax, static_cast<int32_t>(b)};
        }
        const int64_t k_pub = std::min<int64_t>(candidate_topk_blocks, num_blocks);
        if (k_pub < num_blocks) {
          std::nth_element(blk_items, blk_items + k_pub, blk_items + num_blocks, [](const auto& a, const auto& b) {
            return a.first != b.first ? (a.first > b.first) : (a.second < b.second);
          });
        }
        int32_t* p_dst = pub_ptr + t * candidate_topk_blocks;
        for (int64_t i = 0; i < k_pub; ++i) {
          p_dst[i] = (blk_items[i].first > -std::numeric_limits<float>::infinity()) ? blk_items[i].second : -1;
        }
      }

      // 2. Collect finite (score, slot) pairs (filtered by candidate blocks if consumer layer)
      int64_t n_valid = 0;
      if (cand_ptr != nullptr) {
        const int32_t* c_row = cand_ptr + t * cand_k;
        const int64_t bs = candidate_block_size;
        for (int64_t c = 0; c < cand_k; ++c) {
          const int64_t blk = static_cast<int64_t>(c_row[c]);
          if (blk < 0) continue;
          const int64_t p0 = blk * bs;
          if (p0 >= len) continue;
          const int64_t p1 = std::min<int64_t>(len, p0 + bs);
          for (int64_t p = p0; p < p1; ++p) {
            const float v = s_row[p];
            if (std::isfinite(v)) {
              items[n_valid++] = {v, slots_ptr[p]};
            }
          }
        }
      } else {
        for (int64_t p = 0; p < len; ++p) {
          const float v = s_row[p];
          if (std::isfinite(v)) {
            items[n_valid++] = {v, slots_ptr[p]};
          }
        }
      }

      const int64_t cnt = std::min<int64_t>(topk, n_valid);
      if (cnt < n_valid) {
        std::nth_element(items, items + cnt, items + n_valid, [](const auto& a, const auto& b) {
          return a.first != b.first ? (a.first > b.first) : (a.second < b.second);
        });
      }
      int64_t* sel_dst = sel_ptr + t * topk;
      for (int64_t i = 0; i < cnt; ++i) {
        sel_dst[i] = items[i].second;
      }
    }
  });

  return std::make_tuple(selected, published);
}
