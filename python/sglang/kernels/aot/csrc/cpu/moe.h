#pragma once
#include "gemm.h"
#include "vec.h"
#include "workspace.h"

template <typename scalar_t>
inline void fill_stub(scalar_t* __restrict__ out, scalar_t val, int64_t size) {
  using Vec = at::vec::Vectorized<scalar_t>;
  const Vec data_vec(val);
  at::vec::map<scalar_t>([data_vec](Vec out) { return out = data_vec; }, out, out, size);
}

template <typename scalar_t>
inline void copy_stub(scalar_t* __restrict__ out, const scalar_t* __restrict__ input, int64_t size) {
  using Vec = at::vec::Vectorized<scalar_t>;
  constexpr int kVecSize = Vec::size();
  int64_t d;
#pragma GCC unroll 4
  for (d = 0; d <= size - kVecSize; d += kVecSize) {
    Vec data = Vec::loadu(input + d);
    data.store(out + d);
  }
  for (; d < size; ++d) {
    out[d] = input[d];
  }
}

template <>
inline void copy_stub<uint8_t>(uint8_t* __restrict__ out, const uint8_t* __restrict__ input, int64_t size) {
  // size might be 64x + 32
  std::memcpy(out, input, size * sizeof(uint8_t));
}

template <typename scalar_t, typename input_t>
inline void copy_mul_stub(scalar_t* __restrict__ out, const input_t* __restrict__ input, float weight, int64_t size) {
  static_assert(
      std::is_same_v<input_t, float> || std::is_same_v<input_t, scalar_t>,
      "copy_mul_stub only supports input_t == float or input_t == scalar_t");
  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;
  constexpr int kVecSize = bVec::size();
  const fVec weight_vec = fVec(weight);
  int64_t d;
#pragma GCC unroll 4
  for (d = 0; d <= size - kVecSize; d += kVecSize) {
    auto [x0, x1] = load_float_vec2(input + d);
    bVec out_vec = convert_from_float_ext<scalar_t>(x0 * weight_vec, x1 * weight_vec);
    out_vec.store(out + d);
  }
  for (; d < size; ++d) {
    out[d] = static_cast<scalar_t>(input[d] * weight);
  }
}

// acc from [topk, K] to [K]
template <typename scalar_t>
inline void sum_stub(scalar_t* __restrict__ out, const scalar_t* __restrict__ input, int64_t topk, int64_t K) {
  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;
  constexpr int kVecSize = bVec::size();
  if (topk == 1) {
    // do copy for topk = 1
    copy_stub(out, input, K);
  } else {
    // do sum for topk != 1
    int64_t d;
#pragma GCC unroll 4
    for (d = 0; d <= K - kVecSize; d += kVecSize) {
      fVec sum_fvec0 = fVec(0.f);
      fVec sum_fvec1 = fVec(0.f);
      for (int t = 0; t < topk; ++t) {
        auto [x_fvec0, x_fvec1] = load_float_vec2(input + t * K + d);
        sum_fvec0 += x_fvec0;
        sum_fvec1 += x_fvec1;
      }
      bVec out_bvec = convert_from_float_ext<scalar_t>(sum_fvec0, sum_fvec1);
      out_bvec.store(out + d);
    }
    for (; d < K; ++d) {
      float sum_val = 0.f;
      for (int t = 0; t < topk; ++t) {
        sum_val += static_cast<float>(input[t * K + d]);
      }
      out[d] = static_cast<scalar_t>(sum_val);
    }
  }
}

// out = input + input2 * scale
template <typename scalar_t, typename input_t>
inline void add_mul_stub(
    scalar_t* __restrict__ out,
    const input_t* __restrict__ input,
    const scalar_t* __restrict__ input2,
    float scale,
    int64_t size) {
  static_assert(
      std::is_same_v<input_t, float> || std::is_same_v<input_t, scalar_t>,
      "add_mul_stub only supports input_t == float or input_t == scalar_t");

  // out = input (without scale factor)
  if (input2 == nullptr) {
    copy_stub(out, input, size);
    return;
  }

  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;
  constexpr int kVecSize = bVec::size();
  const fVec s_vec = fVec(scale);
  int64_t d;
#pragma GCC unroll 4
  for (d = 0; d <= size - kVecSize; d += kVecSize) {
    auto [x0, x1] = load_float_vec2(input + d);
    auto [y0, y1] = load_float_vec2(input2 + d);
    x0 = x0 + y0 * s_vec;
    x1 = x1 + y1 * s_vec;
    bVec out_vec = convert_from_float_ext<scalar_t>(x0, x1);
    out_vec.store(out + d);
  }
  for (; d < size; ++d) {
    out[d] = static_cast<scalar_t>(input[d] + float(input2[d]) * scale);
  }
}

template <typename scalar_t, typename input_t>
inline void silu_and_mul_stub(
    scalar_t* __restrict__ out, const input_t* __restrict__ input, const input_t* __restrict__ input2, int64_t size) {
  static_assert(
      std::is_same_v<input_t, float> || std::is_same_v<input_t, scalar_t>,
      "silu_and_mul_stub only supports input_t == float or input_t == scalar_t");
  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;

  // no remainder
#pragma GCC unroll 4
  for (int64_t d = 0; d < size; d += bVec::size()) {
    auto [x0, x1] = load_float_vec2(input + d);
    auto [y0, y1] = load_float_vec2(input2 + d);
    x0 = fast_silu(x0) * y0;
    x1 = fast_silu(x1) * y1;
    bVec out_vec = convert_from_float_ext<scalar_t>(x0, x1);
    out_vec.store(out + d);
  }
}

template <typename scalar_t, typename input_t>
inline void gelu_and_mul_stub(
    scalar_t* __restrict__ out, const input_t* __restrict__ input, const input_t* __restrict__ input2, int64_t size) {
  static_assert(
      std::is_same_v<input_t, float> || std::is_same_v<input_t, scalar_t>,
      "gelu_and_mul_stub only supports input_t == float or input_t == scalar_t");
  using bVec = at::vec::Vectorized<scalar_t>;

  // no remainder
#pragma GCC unroll 4
  for (int64_t d = 0; d < size; d += bVec::size()) {
    auto [x0, x1] = load_float_vec2(input + d);
    auto [y0, y1] = load_float_vec2(input2 + d);
    x0 = fast_gelu(x0) * y0;
    x1 = fast_gelu(x1) * y1;
    bVec out_vec = convert_from_float_ext<scalar_t>(x0, x1);
    out_vec.store(out + d);
  }
}

template <typename scalar_t, typename input_t>
inline void relu2_stub(scalar_t* __restrict__ out, const input_t* __restrict__ input, int64_t size) {
  static_assert(
      std::is_same_v<input_t, float> || std::is_same_v<input_t, scalar_t>,
      "relu2_stub only supports input_t == float or input_t == scalar_t");
  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;
  const fVec zero = fVec(0.f);

  int64_t d = 0;
#pragma GCC unroll 4
  for (; d <= size - bVec::size(); d += bVec::size()) {
    auto [x0, x1] = load_float_vec2(input + d);
    x0 = at::vec::maximum(x0, zero);
    x1 = at::vec::maximum(x1, zero);
    x0 = x0 * x0;
    x1 = x1 * x1;
    bVec out_vec = convert_from_float_ext<scalar_t>(x0, x1);
    out_vec.store(out + d);
  }
  for (; d < size; ++d) {
    float x_val = std::max(static_cast<float>(input[d]), 0.f);
    out[d] = static_cast<scalar_t>(x_val * x_val);
  }
}

template <typename scalar_t, typename input_t>
inline void silu_and_mul_clamp_stub(
    scalar_t* __restrict__ out,
    const input_t* __restrict__ input,
    const input_t* __restrict__ input2,
    int64_t size,
    const float swiglu_limit) {
  static_assert(
      std::is_same_v<input_t, float> || std::is_same_v<input_t, scalar_t>,
      "silu_and_mul_clamp_stub only supports input_t == float or input_t == scalar_t");
  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;
  const fVec limit_v = fVec(swiglu_limit);
  const fVec nlimit_v = fVec(-swiglu_limit);

  int64_t d = 0;
#pragma GCC unroll 4
  for (; d <= size - bVec::size(); d += bVec::size()) {
    auto [x0, x1] = load_float_vec2(input + d);
    auto [y0, y1] = load_float_vec2(input2 + d);
    x0 = at::vec::minimum(x0, limit_v);
    x1 = at::vec::minimum(x1, limit_v);
    y0 = at::vec::minimum(limit_v, at::vec::maximum(nlimit_v, y0));
    y1 = at::vec::minimum(limit_v, at::vec::maximum(nlimit_v, y1));
    x0 = fast_silu(x0) * y0;
    x1 = fast_silu(x1) * y1;
    bVec out_vec = convert_from_float_ext<scalar_t>(x0, x1);
    out_vec.store(out + d);
  }
  for (; d < size; ++d) {
    float x_val = std::min(static_cast<float>(input[d]), swiglu_limit);
    float y_val = std::clamp(static_cast<float>(input2[d]), -swiglu_limit, swiglu_limit);
    out[d] = static_cast<scalar_t>((x_val / (1.f + std::exp(-x_val))) * y_val);
  }
}

template <typename scalar_t, typename input_t>
inline void clamp_sigmoid_and_mul_stub(
    scalar_t* __restrict__ out, const input_t* __restrict__ input, int64_t size, const float alpha, const float limit) {
  static_assert(
      std::is_same_v<input_t, float> || std::is_same_v<input_t, scalar_t>,
      "clamp_sigmoid_and_mul_stub only supports input_t == float or input_t == scalar_t");
  using bVec = at::vec::Vectorized<scalar_t>;
  using fVec = at::vec::Vectorized<float>;
  const fVec one = fVec(1.f);
  const fVec limit_v = fVec(limit);
  const fVec nlimit_v = fVec(-limit);
  const fVec alpha_v = fVec(alpha);

#pragma GCC unroll 4
  for (int64_t d = 0; d < 2 * size; d += bVec::size()) {
    auto [x0_, y0_] = load_float_vec2(input + d);
    auto [x0, y0] = at::vec::deinterleave2<float>(x0_, y0_);

    x0 = at::vec::minimum(x0, limit_v);
    y0 = at::vec::minimum(limit_v, at::vec::maximum(nlimit_v, y0));
    x0 = fast_sigmoid_glu(x0, alpha_v) * (y0 + one);
    store_from_float_ext(out + d / 2, x0);
  }
}

// Per-thread B_tmp element count covering paired Stage 1 (2 * BLOCK_N * K) and Stage 2 (BLOCK_N * N).
template <typename T>
inline int64_t moe_btmp_elems_per_thread(int64_t N, int64_t K) {
  constexpr int64_t BLOCK_N = block_size_n();
  return std::max(
      int64_t(get_cache_blocks<T>(2 * BLOCK_N * K)) * 2 * BLOCK_N * K,
      int64_t(get_cache_blocks<T>(BLOCK_N * N)) * BLOCK_N * N);
}

// Cap Stage 2 pre-unpacked w2 buffer in B_tmp for quantized MoE (INT4 / MXFP4 W4A8 / FP8 W8A16);
// returns 0 on decode, if exceeding kMaxMoePreunpackBytes, or if expanding B_tmp would exceed kMaxCachedWorkspaceBytes.
constexpr int64_t kMaxMoePreunpackBytes = 512LL * 1024 * 1024;

inline int64_t
moe_b2_unpacked_bytes(CPUQuantMethod quant, int64_t M, int64_t N, int64_t K, int64_t E, int64_t topk, int num_threads) {
  if (M * topk < 8 * E) {
    return 0;
  }
  const bool is_fp8 = (quant == CPUQuantMethod::FP8_W8A16);
  const bool is_w4a8 = (quant == CPUQuantMethod::INT4_W4A8 || quant == CPUQuantMethod::MXFP4_W4A8_INT8);
  if (!is_fp8 && !is_w4a8) {
    return 0;
  }
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n();
  const int64_t elem_size = is_fp8 ? static_cast<int64_t>(sizeof(uint16_t)) : 1;
  const int64_t bytes = E * div_up(K, BLOCK_N) * BLOCK_N * N * elem_size;
  if (bytes > kMaxMoePreunpackBytes) {
    return 0;
  }
  const int64_t b_thread_bytes =
      num_threads * (is_fp8
                         ? (moe_btmp_elems_per_thread<at::Float8_e4m3fn>(N, K) * static_cast<int64_t>(sizeof(uint16_t)))
                         : moe_btmp_elems_per_thread<int8_t>(N, K));
  if (bytes <= b_thread_bytes) {
    return bytes;
  }
  static_assert(kInt4W4A8KBlock == kMxfp4W4A8ActGroupSize);
  const int64_t max_num_tokens_padded = M * topk + E * (BLOCK_M - 1);
  const int64_t max_num_blocks = div_up(max_num_tokens_padded, BLOCK_M);
  const int64_t align_elems =
      max_num_tokens_padded + max_num_blocks + (num_threads + 1) * E + (E + 1) + (max_num_blocks + 1);
  size_t total = cpu::align_up_bytes(static_cast<size_t>(bytes), cpu::kWorkspaceAlign) +
                 cpu::align_up_bytes(
                     static_cast<size_t>(num_threads * BLOCK_M * K * get_act_elem_size(quant)), cpu::kWorkspaceAlign) +
                 cpu::align_up_bytes(static_cast<size_t>(align_elems) * sizeof(int32_t), cpu::kWorkspaceAlign) +
                 cpu::align_up_bytes(static_cast<size_t>(M * topk * N) * sizeof(uint16_t), cpu::kWorkspaceAlign) +
                 cpu::align_up_bytes(static_cast<size_t>(M * topk * K) * sizeof(uint16_t), cpu::kWorkspaceAlign);
  if (is_w4a8) {
    const int64_t act_scale_elems = std::max(M * div_up(K, kInt4W4A8KBlock), M * topk * div_up(N, kInt4W4A8KBlock));
    total += cpu::align_up_bytes(static_cast<size_t>(std::max(M * K, M * topk * N)), cpu::kWorkspaceAlign) +
             cpu::align_up_bytes(static_cast<size_t>(act_scale_elems) * sizeof(float), cpu::kWorkspaceAlign) +
             cpu::align_up_bytes(static_cast<size_t>(act_scale_elems) * sizeof(int32_t), cpu::kWorkspaceAlign);
  }
  return total <= cpu::kMaxCachedWorkspaceBytes ? bytes : 0;
}

struct MoeExpertRange {
  int32_t mb0;
  int32_t mb1;
};

// [NB]: Build load-balanced expert block ranges [mb0, mb1) from expert_ids[0..MB).
//
//  * Fast path (decode): if every active expert has 1 block, return raw order.
//  * Hot-expert split: only split skewed experts exceeding max_blocks into equal
//    chunks to prevent single-thread stragglers without extra unpacks on uniform routing.
//  * LPT snake-fold: sort descending by token count and snake-fold into P thread
//    buckets so every contiguous parallel_2d slice has balanced total work.
//  * Heavy/light interleaving: alternate heavy-first / light-first across adjacent
//    buckets so compute-bound (large M) and BW-bound (small M) cores overlap.
inline std::vector<MoeExpertRange> moe_build_expert_ranges(
    const int32_t* __restrict__ expert_ids, const int32_t* __restrict__ offsets, int64_t MB, int64_t E) {
  std::vector<MoeExpertRange> raw;
  raw.reserve(E);
  int32_t max_len = 0;
  for (int64_t mb = 0; mb < MB;) {
    const int32_t eid = expert_ids[mb];
    int64_t mb_end = mb + 1;
    while (mb_end < MB && expert_ids[mb_end] == eid) {
      ++mb_end;
    }
    max_len = std::max(max_len, static_cast<int32_t>(mb_end - mb));
    raw.push_back({static_cast<int32_t>(mb), static_cast<int32_t>(mb_end)});
    mb = mb_end;
  }

  // Small-M decode: every active expert has 1 block; keep original order with zero overhead.
  if (max_len <= 1) {
    return raw;
  }

  // Split experts into balanced chunks:
  //  * Many active experts (num_raw >= num_threads): only split genuinely skewed mega-hot experts
  //    (zero splitting on uniform routing where max_len <= 2 * avg_blocks).
  //  * Few active experts (num_raw < num_threads, e.g. EP rank with 1-4 local experts): target
  //    MB / num_threads blocks per chunk so parallel_2d(num_ranges, NB) saturates the thread pool.
  const int64_t num_threads = std::max<int64_t>(1, at::get_num_threads());
  const int64_t num_raw = static_cast<int64_t>(raw.size());
  const bool few_experts = num_raw < num_threads;
  const int32_t avg_blocks = static_cast<int32_t>(div_up(MB, few_experts ? num_threads : num_raw));
  const int32_t chunk_target = few_experts ? std::max<int32_t>(1, avg_blocks) : std::max<int32_t>(4, avg_blocks);
  const int32_t split_thresh =
      few_experts ? std::max<int32_t>(1, 2 * avg_blocks) : std::max<int32_t>(8, 2 * avg_blocks);
  std::vector<MoeExpertRange> ranges;
  ranges.reserve(raw.size() + MB / chunk_target);
  for (const auto& r : raw) {
    const int32_t len = r.mb1 - r.mb0;
    const int32_t parts = len > split_thresh ? div_up(len, chunk_target) : 1;
    const int32_t q = len / parts;
    const int32_t rem = len % parts;
    int32_t b = r.mb0;
    for (int32_t i = 0; i < parts; ++i) {
      const int32_t step = q + (i < rem ? 1 : 0);
      ranges.push_back({b, b + step});
      b += step;
    }
  }

  const int64_t n = static_cast<int64_t>(ranges.size());
  const int64_t P = std::min<int64_t>(n, num_threads);
  if (n <= P) {
    return ranges;
  }

  // Sort descending by token count, then LPT snake-fold into P contiguous buckets.
  // Alternate heavy-first / light-first across adjacent buckets to overlap compute-bound and BW-bound cores.
  std::sort(ranges.begin(), ranges.end(), [&](const MoeExpertRange& a, const MoeExpertRange& b) {
    return (offsets[a.mb1] - offsets[a.mb0]) > (offsets[b.mb1] - offsets[b.mb0]);
  });

  std::vector<MoeExpertRange> balanced;
  balanced.reserve(n);
  const int64_t rounds = div_up(n, P);
  for (int64_t p = 0; p < P; ++p) {
    const bool reverse_bucket = (p & 1) != 0;
    for (int64_t r_idx = 0; r_idx < rounds; ++r_idx) {
      const int64_t r = reverse_bucket ? (rounds - 1 - r_idx) : r_idx;
      const int64_t col = (r & 1) ? (P - 1 - p) : p;
      const int64_t idx = r * P + col;
      if (idx < n) {
        balanced.push_back(ranges[idx]);
      }
    }
  }
  return balanced;
}

// Expert-grouped 2D loop for MoE: keeps all blocks of an expert range together per N cache-block chunk
// so parallel_2d(num_ranges, NB) never splits a range's weight unpacking across threads.
template <typename T, typename func_t>
inline void loop_2d_experts(
    int64_t ei0,
    int64_t ei1,
    int64_t nb0,
    int64_t nb1,
    int64_t chunk_size,
    const std::vector<MoeExpertRange>& exp_ranges,
    const func_t& f) {
  const int64_t cache_blocks_nb = get_cache_blocks<T>(chunk_size);
  for (int64_t ei = ei0; ei < ei1; ++ei) {
    const int64_t e_mb0 = exp_ranges[ei].mb0;
    const int64_t e_mb1 = exp_ranges[ei].mb1;
    for (int64_t nbb = nb0; nbb < nb1; nbb += cache_blocks_nb) {
      const int64_t nbb_end = std::min(nbb + cache_blocks_nb, nb1);
      for (int64_t mb = e_mb0; mb < e_mb1; ++mb) {
        for (int64_t nb = nbb; nb < nbb_end; ++nb) {
          f(mb, nb, nb - nbb, mb == e_mb0);
        }
      }
    }
  }
}

// Applies gated activation on paired Stage 1 output tiles (C0, C1) and writes into ic1_base [m_size, N].
template <typename scalar_t, typename input_t>
inline void apply_moe_activation_tile(
    scalar_t* __restrict__ ic1_base,
    const input_t* __restrict__ C0,
    const input_t* __restrict__ C1,
    int64_t m_size,
    int64_t N,
    int64_t nb,
    int64_t block_n,
    CPUActMethod act_func,
    float alpha = 0.f,
    float limit = 0.f) {
  if (act_func == CPUActMethod::silu_and_mul) {
    for (int64_t m = 0; m < m_size; ++m) {
      silu_and_mul_stub(ic1_base + m * N + nb * block_n, C0 + m * block_n, C1 + m * block_n, block_n);
    }
  } else if (act_func == CPUActMethod::gelu_and_mul) {
    for (int64_t m = 0; m < m_size; ++m) {
      gelu_and_mul_stub(ic1_base + m * N + nb * block_n, C0 + m * block_n, C1 + m * block_n, block_n);
    }
  } else if (act_func == CPUActMethod::silu_and_mul_clamp) {
    for (int64_t m = 0; m < m_size; ++m) {
      silu_and_mul_clamp_stub(ic1_base + m * N + nb * block_n, C0 + m * block_n, C1 + m * block_n, block_n, limit);
    }
  } else if (act_func == CPUActMethod::swiglu) {
    for (int64_t m = 0; m < m_size; ++m) {
      scalar_t* __restrict__ ic1_row = ic1_base + m * N;
      clamp_sigmoid_and_mul_stub(ic1_row + nb * block_n / 2, C0 + m * block_n, block_n / 2, alpha, limit);
      clamp_sigmoid_and_mul_stub(ic1_row + N / 2 + nb * block_n / 2, C1 + m * block_n, block_n / 2, alpha, limit);
    }
  }
}
