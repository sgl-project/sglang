#include "common.h"
#include "vec.h"

namespace {

struct RopeParams {
  // Standard Q/K layouts interpreted as [B, S, H, D].
  //   2D [S, H * D] -> [1, S, H, D]
  //   3D [S, H, D]  -> [1, S, H, D]
  //   4D               [B, S, H, D]
  int64_t rotary_dim{0};
  int64_t head_size{0};
  int64_t batches{1}, seqlen{1}, num_heads{1}, num_heads_kv{1};
  int64_t q_strideB{0}, q_strideS{0}, q_strideH{0};
  int64_t k_strideB{0}, k_strideS{0}, k_strideH{0};
  // out-of-place destination strides; default to a contiguous [B, S, H, D] output
  int64_t q_out_strideB{0}, q_out_strideS{0}, q_out_strideH{0};
  int64_t k_out_strideB{0}, k_out_strideS{0}, k_out_strideH{0};
  int64_t q_strideD{1}, k_strideD{1};
  int64_t q_out_strideD{1}, k_out_strideD{1};
  at::DimVector row_sizes;
  // Per-row strides for query, key, query_out, key_out, excluding head/feature dimensions.
  std::vector<std::array<int64_t, 4>> row_strides;

  RopeParams() = default;

  RopeParams(const at::Tensor& query, const at::Tensor& key, int64_t head_size_, int64_t rotary_dim_)
      : rotary_dim(rotary_dim_), head_size(head_size_) {
    int64_t ndim = query.dim();
    switch (ndim) {
      case 2:
        seqlen = query.size(0);
        num_heads = query.size(1) / head_size;
        num_heads_kv = key.size(1) / head_size;
        q_strideS = query.stride(0);
        k_strideS = key.stride(0);
        q_strideH = head_size;
        k_strideH = head_size;
        break;
      case 3:
        seqlen = query.size(0);
        num_heads = query.size(1);
        num_heads_kv = key.size(1);
        q_strideS = query.stride(0);
        k_strideS = key.stride(0);
        q_strideH = query.stride(1);
        k_strideH = key.stride(1);
        break;
      case 4:
        batches = query.size(0);
        seqlen = query.size(1);
        num_heads = query.size(2);
        num_heads_kv = key.size(2);
        q_strideB = query.stride(0);
        k_strideB = key.stride(0);
        q_strideS = query.stride(1);
        k_strideS = key.stride(1);
        q_strideH = query.stride(2);
        k_strideH = key.stride(2);
        break;
      default:
        TORCH_CHECK(false, "Expected a 2D/3D/4D tensor, got ", ndim, "D.");
    }
    q_out_strideH = head_size;
    k_out_strideH = head_size;
    q_out_strideS = num_heads * head_size;
    k_out_strideS = num_heads_kv * head_size;
    q_out_strideB = seqlen * q_out_strideS;
    k_out_strideB = seqlen * k_out_strideS;
  }

  RopeParams(
      const at::Tensor& query,
      const at::Tensor& key,
      const at::Tensor& query_out,
      const at::Tensor& key_out,
      int64_t head_dim)
      : rotary_dim(query.size(-1)), head_size(query.size(-1)) {
    num_heads = query.size(head_dim);
    num_heads_kv = key.size(head_dim);
    q_strideH = query.stride(head_dim);
    k_strideH = key.stride(head_dim);
    q_out_strideH = query_out.stride(head_dim);
    k_out_strideH = key_out.stride(head_dim);
    q_strideD = query.stride(-1);
    k_strideD = key.stride(-1);
    q_out_strideD = query_out.stride(-1);
    k_out_strideD = key_out.stride(-1);
    for (int64_t d = 0; d < query.dim() - 1; ++d) {
      if (d == head_dim) {
        continue;
      }
      row_sizes.push_back(query.size(d));
      row_strides.push_back({query.stride(d), key.stride(d), query_out.stride(d), key_out.stride(d)});
      seqlen *= query.size(d);
    }
  }

  RopeParams(const at::Tensor& query, const std::optional<at::Tensor>& key, int64_t rotary_dim_)
      : RopeParams(query, key.value_or(query), rotary_dim_, rotary_dim_) {
    if (!key.has_value()) {
      num_heads_kv = 0;
    }
  }

  inline int64_t rows() const {
    return batches * seqlen;
  }
  inline std::array<int64_t, 4> row_offsets(int64_t row, int64_t b, int64_t s) const {
    std::array<int64_t, 4> offsets{
        b * q_strideB + s * q_strideS,
        b * k_strideB + s * k_strideS,
        b * q_out_strideB + s * q_out_strideS,
        b * k_out_strideB + s * k_out_strideS};
    for (int64_t d = static_cast<int64_t>(row_sizes.size()) - 1; d >= 0; --d) {
      const int64_t index = row % row_sizes[d];
      row /= row_sizes[d];
      for (int j = 0; j < 4; ++j) {
        offsets[j] += index * row_strides[d][j];
      }
    }
    return offsets;
  }
};

enum class RotaryMode {
  Interleaved,  // GPT-J / packed [cos|sin]
  Neox,         // packed [cos|sin]
  NeoxFull,     // split cos/sin each of length head_size (HF rotate_half)
};

// Already-indexed cos/sin rows for apply_rotary_pos_emb style.
template <typename param_t>
struct SplitCosSinRow {
  const param_t* cos;
  const param_t* sin;
  int64_t cos_stride{1};
  int64_t sin_stride{1};
  bool inverse{false};
};

// Already-indexed T/H/W cache rows for 2D mRoPE (no gathered buffer).
template <typename scalar_t>
struct MropeCosSinRow {
  const scalar_t* cache_t;
  const scalar_t* cache_h;
  const scalar_t* cache_w;
  int64_t section_t;
  int64_t section_h;
  int64_t section_w;
  bool interleaved;

  inline const scalar_t* ptr_at(int64_t j) const {
    if (interleaved) {
      if (j % 3 == 1 && j <= section_h * 3) return cache_h;
      if (j % 3 == 2 && j <= section_w * 3) return cache_w;
      return cache_t;
    }
    if (j < section_t) return cache_t;
    if (j < section_t + section_h) return cache_h;
    return cache_w;
  }
};

template <typename scalar_t, RotaryMode rotary_mode>
struct RotaryEmbedInternal;

template <typename scalar_t>
struct RotaryEmbedInternal<scalar_t, RotaryMode::Interleaved> {
  static inline void
  apply(scalar_t* __restrict__ out, const scalar_t* __restrict__ input, const scalar_t* __restrict__ cache, int size) {
    constexpr int kVecSize = at::vec::Vectorized<scalar_t>::size();
    const int half_size = size / 2;

    int d = 0;
    for (; d <= size - kVecSize; d += kVecSize) {
      auto [xy0, xy1] = load_float_vec2(input + d);
      auto [x, y] = at::vec::deinterleave2(xy0, xy1);
      auto cos = load_float_vec(cache + d / 2);
      auto sin = load_float_vec(cache + half_size + d / 2);
      auto out0 = x * cos - y * sin;
      auto out1 = y * cos + x * sin;
      std::tie(xy0, xy1) = at::vec::interleave2(out0, out1);
      convert_from_float_ext<scalar_t>(xy0, xy1).store(out + d);
    }
    for (; d < size; d += 2) {
      float x = input[d], y = input[d + 1];
      float cos = cache[d >> 1], sin = cache[half_size + (d >> 1)];
      out[d] = static_cast<scalar_t>(x * cos - y * sin);
      out[d + 1] = static_cast<scalar_t>(y * cos + x * sin);
    }
  }

  template <typename param_t>
  static inline void
  apply(scalar_t* __restrict__ out, const scalar_t* __restrict__ input, SplitCosSinRow<param_t> cache, int size) {
    constexpr int kVecSize = 2 * at::vec::Vectorized<float>::size();

    int d = 0;
#pragma GCC unroll 4
    for (; d <= size - kVecSize; d += kVecSize) {
      auto [xy0, xy1] = load_float_vec2(input + d);
      auto [x, y] = at::vec::deinterleave2(xy0, xy1);
      auto [f0, f1] = load_float_vec2(cache.cos + d);
      auto [cos, sin] = at::vec::deinterleave2(f0, f1);
      if (cache.inverse) {
        sin = sin.neg();
      }
      std::tie(xy0, xy1) = at::vec::interleave2(x * cos - y * sin, y * cos + x * sin);
      store_float_vec2(out + d, xy0, xy1);
    }
    for (; d < size; d += 2) {
      float x = static_cast<float>(input[d]), y = static_cast<float>(input[d + 1]);
      float cos = static_cast<float>(cache.cos[d]);
      float sin = static_cast<float>(cache.sin[d]);
      if (cache.inverse) {
        sin = -sin;
      }
      out[d] = static_cast<scalar_t>(x * cos - y * sin);
      out[d + 1] = static_cast<scalar_t>(y * cos + x * sin);
    }
  }

  // mRoPE: cos/sin may come from different T/H/W rows per pair index.
  static inline void
  apply(scalar_t* __restrict__ out, const scalar_t* __restrict__ input, MropeCosSinRow<scalar_t> cache, int size) {
    const int half_size = size / 2;
    for (int j = 0; j < half_size; ++j) {
      const scalar_t* src = cache.ptr_at(j);
      float cos = src[j], sin = src[j + half_size];
      float x = input[2 * j], y = input[2 * j + 1];
      out[2 * j] = static_cast<scalar_t>(x * cos - y * sin);
      out[2 * j + 1] = static_cast<scalar_t>(y * cos + x * sin);
    }
  }
};

template <typename scalar_t>
struct RotaryEmbedInternal<scalar_t, RotaryMode::Neox> {
  static inline void
  apply(scalar_t* __restrict__ out, const scalar_t* __restrict__ input, const scalar_t* __restrict__ cache, int size) {
    constexpr int kVecSize = at::vec::Vectorized<scalar_t>::size();

    const int half_size = size / 2;
    int d = 0;
    for (; d <= half_size - kVecSize; d += kVecSize) {
      auto [x0, x1] = load_float_vec2(input + d);
      auto [y0, y1] = load_float_vec2(input + half_size + d);
      auto [cos0, cos1] = load_float_vec2(cache + d);
      auto [sin0, sin1] = load_float_vec2(cache + half_size + d);
      auto out0 = x0 * cos0 - y0 * sin0;
      auto out1 = x1 * cos1 - y1 * sin1;
      auto out2 = y0 * cos0 + x0 * sin0;
      auto out3 = y1 * cos1 + x1 * sin1;
      convert_from_float_ext<scalar_t>(out0, out1).store(out + d);
      convert_from_float_ext<scalar_t>(out2, out3).store(out + half_size + d);
    }
    for (; d < half_size; ++d) {
      float x = input[d], y = input[d + half_size];
      float cos = cache[d], sin = cache[d + half_size];
      out[d] = static_cast<scalar_t>(x * cos - y * sin);
      out[d + half_size] = static_cast<scalar_t>(y * cos + x * sin);
    }
  }

  // mRoPE: cos/sin may come from different T/H/W rows per rotary index.
  static inline void
  apply(scalar_t* __restrict__ out, const scalar_t* __restrict__ input, MropeCosSinRow<scalar_t> cache, int size) {
    const int half_size = size / 2;
    for (int j = 0; j < half_size; ++j) {
      const scalar_t* src = cache.ptr_at(j);
      float cos = src[j], sin = src[j + half_size];
      float x = input[j], y = input[j + half_size];
      out[j] = static_cast<scalar_t>(x * cos - y * sin);
      out[j + half_size] = static_cast<scalar_t>(y * cos + x * sin);
    }
  }
};

template <typename scalar_t>
struct RotaryEmbedInternal<scalar_t, RotaryMode::NeoxFull> {
  template <typename CosT>
  static inline void apply(
      scalar_t* __restrict__ out,
      const scalar_t* __restrict__ input,
      SplitCosSinRow<CosT> cache,
      int size,
      int64_t input_stride = 1,
      int64_t output_stride = 1) {
    // load_float_vec2/store_float_vec2 move two float vectors per call, for float and reduced alike
    constexpr int kVecSize = 2 * at::vec::Vectorized<float>::size();
    const int half_size = size / 2;
    int d = 0;
    if (input_stride == 1 && output_stride == 1 && cache.cos_stride == 1 && cache.sin_stride == 1) {
      for (; d <= half_size - kVecSize; d += kVecSize) {
        auto [x0, x1] = load_float_vec2(input + d);
        auto [y0, y1] = load_float_vec2(input + half_size + d);
        auto [cos_x0, cos_x1] = load_float_vec2(cache.cos + d);
        auto [sin_x0, sin_x1] = load_float_vec2(cache.sin + d);
        auto [cos_y0, cos_y1] = load_float_vec2(cache.cos + half_size + d);
        auto [sin_y0, sin_y1] = load_float_vec2(cache.sin + half_size + d);
        auto out0 = x0 * cos_x0 - y0 * sin_x0;
        auto out1 = x1 * cos_x1 - y1 * sin_x1;
        auto out2 = y0 * cos_y0 + x0 * sin_y0;
        auto out3 = y1 * cos_y1 + x1 * sin_y1;
        store_float_vec2(out + d, out0, out1);
        store_float_vec2(out + half_size + d, out2, out3);
      }
    }
    for (; d < half_size; ++d) {
      float x = input[d * input_stride], y = input[(d + half_size) * input_stride];
      float cos_x = static_cast<float>(cache.cos[d * cache.cos_stride]);
      float sin_x = static_cast<float>(cache.sin[d * cache.sin_stride]);
      float cos_y = static_cast<float>(cache.cos[(d + half_size) * cache.cos_stride]);
      float sin_y = static_cast<float>(cache.sin[(d + half_size) * cache.sin_stride]);
      out[d * output_stride] = static_cast<scalar_t>(x * cos_x - y * sin_x);
      out[(d + half_size) * output_stride] = static_cast<scalar_t>(y * cos_y + x * sin_y);
    }
  }
};

template <typename scalar_t, RotaryMode mode, bool inplace, typename CachePos>
void rotary_embedding_kernel_impl(
    scalar_t* __restrict__ query_out,
    scalar_t* __restrict__ key_out,
    scalar_t* __restrict__ query,
    scalar_t* __restrict__ key,
    const RopeParams& p,
    const CachePos& cache_pos) {
  at::parallel_for(0, p.rows(), 0, [&](int64_t begin, int64_t end) {
    int64_t bs = 0, seq = 0;
    data_index_init(begin, bs, p.batches, seq, p.seqlen);
    for (int64_t i = begin; i < end; ++i) {
      auto cache = cache_pos(i);
      const auto offsets = p.row_offsets(i, bs, seq);
      for (int64_t h = 0; h < p.num_heads; ++h) {
        scalar_t* q_in = query + offsets[0] + h * p.q_strideH;
        scalar_t* q_out;
        if constexpr (inplace) {
          q_out = q_in;
        } else {
          q_out = query_out + offsets[2] + h * p.q_out_strideH;
        }
        if constexpr (mode == RotaryMode::NeoxFull) {
          RotaryEmbedInternal<scalar_t, mode>::apply(
              q_out, q_in, cache, p.rotary_dim, p.q_strideD, inplace ? p.q_strideD : p.q_out_strideD);
        } else {
          RotaryEmbedInternal<scalar_t, mode>::apply(q_out, q_in, cache, p.rotary_dim);
        }
      }
      for (int64_t h = 0; h < p.num_heads_kv; ++h) {
        scalar_t* k_in = key + offsets[1] + h * p.k_strideH;
        scalar_t* k_out;
        if constexpr (inplace) {
          k_out = k_in;
        } else {
          k_out = key_out + offsets[3] + h * p.k_out_strideH;
        }
        if constexpr (mode == RotaryMode::NeoxFull) {
          RotaryEmbedInternal<scalar_t, mode>::apply(
              k_out, k_in, cache, p.rotary_dim, p.k_strideD, inplace ? p.k_strideD : p.k_out_strideD);
        } else {
          RotaryEmbedInternal<scalar_t, mode>::apply(k_out, k_in, cache, p.rotary_dim);
        }
      }
      data_index_step(bs, p.batches, seq, p.seqlen);
    }
  });
}

}  // namespace

// query: [num_tokens, num_heads, head_dim]
// key:   [num_tokens, num_heads, head_dim]
// cos:   [num_tokens, head_dim]
// sin:   [num_tokens, head_dim]
// Gemma 4's vision tower rotates ndim = 2 head_dim chunks independently, so
// this is the neox/rotate_half rope run once per chunk, in place.
void apply_multidimensional_rope_cpu(at::Tensor& query, at::Tensor& key, at::Tensor& cos, at::Tensor& sin) {
  CHECK_DIM(3, query);
  const auto input_dtype = query.scalar_type();
  int64_t num_tokens = query.size(0);
  int64_t num_heads = query.size(1);
  int64_t head_size = query.size(2);

  CHECK_LAST_DIM_CONTIGUOUS_INPUT(query);
  CHECK_INPUT_SHAPE_DTYPE<true>(key, {num_tokens, num_heads, head_size}, input_dtype);
  CHECK_INPUT_SHAPE_DTYPE<false>(cos, {num_tokens, head_size}, cos.scalar_type());
  CHECK_INPUT_SHAPE_DTYPE<false>(sin, {num_tokens, head_size}, sin.scalar_type());
  CHECK_EQ(cos.scalar_type(), sin.scalar_type());

  constexpr int64_t ndim = 2;
  TORCH_CHECK(
      head_size % (2 * ndim) == 0, "head_size must be divisible by ", 2 * ndim, " for ndim = ", ndim, " rotary chunks");
  const int64_t chunk_size = head_size / ndim;

  const RopeParams p{query, key, head_size, chunk_size};
  CPU_DISPATCH_REDUCED_FLOATING_TYPES_EXT(input_dtype, cos.scalar_type(), [&] {
    scalar_t* q_ptr = query.data_ptr<scalar_t>();
    scalar_t* k_ptr = key.data_ptr<scalar_t>();
    const param_t* cos_ptr = cos.data_ptr<param_t>();
    const param_t* sin_ptr = sin.data_ptr<param_t>();
    for (int64_t d = 0; d < ndim; ++d) {
      const int64_t offset = d * chunk_size;
      auto cache_pos = [cos_ptr, sin_ptr, head_size, offset](int64_t token) -> SplitCosSinRow<param_t> {
        return {cos_ptr + token * head_size + offset, sin_ptr + token * head_size + offset};
      };
      rotary_embedding_kernel_impl<scalar_t, RotaryMode::NeoxFull, true>(
          q_ptr + offset, k_ptr + offset, q_ptr + offset, k_ptr + offset, p, cache_pos);
    }
  });
}

// 2D/3D/4D inputs are handled in-place; the Python wrapper clones 3D inputs.
void rotary_embedding_cpu(
    at::Tensor& positions,
    at::Tensor& query,
    at::Tensor& key,
    int64_t head_size,
    at::Tensor& cos_sin_cache,
    bool is_neox) {
  CHECK_DIM(1, positions);
  const auto input_dim = query.dim();
  const auto input_dtype = query.scalar_type();
  TORCH_CHECK(input_dim >= 2 && input_dim <= 4, "Query/Key must be 2D/3D/4D, got ", input_dim, "D.");

  CHECK_DIM(2, cos_sin_cache);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(query);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(key);
  TORCH_CHECK(positions.scalar_type() == at::kLong, "expect positions to be int64, got ", positions.scalar_type());
  TORCH_CHECK(input_dtype == key.scalar_type(), "query and key must have the same data type");
  TORCH_CHECK(input_dtype == cos_sin_cache.scalar_type(), "query and cos_sin_cache must have the same data type");

  int64_t rotary_dim = cos_sin_cache.size(1);
  const RopeParams p{query, key, head_size, rotary_dim};
  TORCH_CHECK(p.rotary_dim <= p.head_size, "rotary_dim must be <= head_size");
  TORCH_CHECK(p.rotary_dim % 2 == 0, "rotary_dim must be even");
  TORCH_CHECK(positions.numel() == p.rows(), "positions.numel() must equal batch * seqlen");

  if (input_dim <= 3) {
    CHECK_EQ(key.size(0), query.size(0));
  }
  if (input_dim == 2) {
    CHECK_EQ(query.size(1), p.num_heads * p.head_size);
    CHECK_EQ(key.size(1), p.num_heads_kv * p.head_size);
  }
  if (input_dim == 3) {
    // out-of-place path: align with legacy behavior, no partial rotary
    CHECK_EQ(query.size(-1), rotary_dim);
    CHECK_EQ(key.size(-1), rotary_dim);
    CHECK_EQ(head_size, rotary_dim);
  }
  if (input_dim == 4) {
    CHECK_EQ(query.size(0), key.size(0));
    CHECK_EQ(query.size(1), key.size(1));
  }

  AT_DISPATCH_REDUCED_FLOATING_TYPES(input_dtype, "rotary_embedding_cpu", [&] {
    const scalar_t* cache_base = cos_sin_cache.data_ptr<scalar_t>();
    const int64_t* pos_ptr = positions.data_ptr<int64_t>();
    auto cache_pos = [cache_base, pos_ptr, rotary_dim](int64_t token) -> const scalar_t* {
      return cache_base + pos_ptr[token] * rotary_dim;
    };

    scalar_t* q_ptr = query.data_ptr<scalar_t>();
    scalar_t* k_ptr = key.data_ptr<scalar_t>();
    if (is_neox) {
      rotary_embedding_kernel_impl<scalar_t, RotaryMode::Neox, true>(q_ptr, k_ptr, q_ptr, k_ptr, p, cache_pos);
    } else {
      rotary_embedding_kernel_impl<scalar_t, RotaryMode::Interleaved, true>(q_ptr, k_ptr, q_ptr, k_ptr, p, cache_pos);
    }
  });
}

// Matches apply_rotary_pos_emb_native_eager math, updating query/key in place.
// query: [..., num_heads, head_size], with num_heads at unsqueeze_dim
// key:   [..., num_kv_heads, head_size]
// cos/sin: query's shape with the unsqueeze_dim axis removed, e.g.
//   3D query [num_tokens, num_heads, head_size], cos [num_tokens, head_size], unsqueeze_dim = 1
//   4D query [batch, num_heads, seq_len, head_size], cos [batch, seq_len, head_size], unsqueeze_dim = 1
void apply_rotary_pos_emb_cpu(
    at::Tensor& query, at::Tensor& key, at::Tensor& cos, at::Tensor& sin, int64_t unsqueeze_dim) {
  const int64_t ndim = query.dim();
  TORCH_CHECK(ndim >= 3, "query/key must be at least 3D [..., num_heads, head_size], got ", ndim, "D.");
  CHECK_EQ(key.dim(), ndim);
  CHECK_EQ(cos.dim(), ndim - 1);
  CHECK_EQ(sin.dim(), ndim - 1);
  // negative unsqueeze_dim counts from the end of query, as in cos.unsqueeze(unsqueeze_dim)
  if (unsqueeze_dim < 0) {
    unsqueeze_dim += ndim;
  }
  TORCH_CHECK(unsqueeze_dim >= 0 && unsqueeze_dim < ndim - 1, "invalid unsqueeze_dim ", unsqueeze_dim);

  const auto input_dtype = query.scalar_type();
  CHECK_EQ(key.scalar_type(), input_dtype);
  CHECK_EQ(sin.scalar_type(), cos.scalar_type());

  const int64_t head_size = query.size(-1);
  TORCH_CHECK(head_size % 2 == 0, "head_size must be even");
  CHECK_EQ(key.size(-1), head_size);
  CHECK_EQ(cos.size(-1), head_size);
  CHECK_EQ(sin.size(-1), head_size);

  for (int64_t d = 0; d < ndim - 1; ++d) {
    if (d == unsqueeze_dim) {
      continue;
    }
    const int64_t cos_d = d < unsqueeze_dim ? d : d - 1;
    CHECK_EQ(key.size(d), query.size(d));
    CHECK_EQ(cos.size(cos_d), query.size(d));
    CHECK_EQ(sin.size(cos_d), query.size(d));
  }

  const RopeParams p{query, key, query, key, unsqueeze_dim};
  const auto cos_strides = cos.strides(), sin_strides = sin.strides();

  CPU_DISPATCH_FLOATING_TYPES_EXT(input_dtype, cos.scalar_type(), [&] {
    scalar_t* q_ptr = query.data_ptr<scalar_t>();
    scalar_t* k_ptr = key.data_ptr<scalar_t>();
    const param_t* cos_ptr = cos.data_ptr<param_t>();
    const param_t* sin_ptr = sin.data_ptr<param_t>();
    auto cache_pos = [&](int64_t row) -> SplitCosSinRow<param_t> {
      int64_t cos_offset = 0, sin_offset = 0;
      for (int64_t d = static_cast<int64_t>(p.row_sizes.size()) - 1; d >= 0; --d) {
        const int64_t index = row % p.row_sizes[d];
        row /= p.row_sizes[d];
        cos_offset += index * cos_strides[d];
        sin_offset += index * sin_strides[d];
      }
      return {cos_ptr + cos_offset, sin_ptr + sin_offset, cos.stride(-1), sin.stride(-1)};
    };
    rotary_embedding_kernel_impl<scalar_t, RotaryMode::NeoxFull, true>(q_ptr, k_ptr, q_ptr, k_ptr, p, cache_pos);
  });
}

// positions: [num_tokens] (text only) or [3, num_tokens] (T/H/W positions with multimodal inputs)
// query: [num_tokens, num_heads * head_size]
// key: [num_tokens, num_kv_heads * head_size]
// cos_sin_cache: [max_position_embeddings, rotary_dim]
// mrope_section: [t, h, w]
void multimodal_rotary_embedding_cpu(
    at::Tensor& positions,
    at::Tensor& query,
    at::Tensor& key,
    int64_t head_size,
    at::Tensor& cos_sin_cache,
    const std::optional<std::vector<int64_t>>& mrope_section,
    bool mrope_interleaved,
    bool is_neox) {
  TORCH_CHECK(positions.dim() == 1 || positions.dim() == 2, "positions must be a 1D or 2D tensor");
  CHECK_EQ(positions.scalar_type(), at::kLong);
  CHECK_DIM(2, query);

  const auto input_dtype = query.scalar_type();
  int64_t rotary_dim = cos_sin_cache.size(1);
  int64_t num_tokens = positions.size(-1);

  CHECK_LAST_DIM_CONTIGUOUS_INPUT(query);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(key);
  CHECK_EQ(query.size(0), num_tokens);
  CHECK_EQ(key.size(0), num_tokens);
  CHECK_EQ(query.size(-1) % head_size, 0);
  CHECK_EQ(key.size(-1) % head_size, 0);
  CHECK_EQ(input_dtype, key.scalar_type());
  CHECK_INPUT_SHAPE_DTYPE<false>(cos_sin_cache, {cos_sin_cache.size(0), rotary_dim}, input_dtype);

  const RopeParams p{query, key, head_size, rotary_dim};
  TORCH_CHECK(p.rotary_dim <= p.head_size, "rotary_dim must be <= head_size");
  TORCH_CHECK(p.rotary_dim % 2 == 0, "rotary_dim must be even");
  TORCH_CHECK(positions.size(-1) == p.rows(), "positions.size(-1) must equal batch * seqlen");

  AT_DISPATCH_REDUCED_FLOATING_TYPES(input_dtype, "multimodal_rotary_embedding_cpu", [&] {
    const scalar_t* cache_base = cos_sin_cache.data_ptr<scalar_t>();
    const int64_t* pos_ptr = positions.data_ptr<int64_t>();
    scalar_t* q_ptr = query.data_ptr<scalar_t>();
    scalar_t* k_ptr = key.data_ptr<scalar_t>();

    if (positions.dim() == 2) {
      TORCH_CHECK(mrope_section.has_value(), "mrope_section must be provided when positions is 2D");
      auto mrope_section_val = mrope_section.value();
      CHECK_EQ(mrope_section_val.size(), 3);
      CHECK_EQ(positions.size(0), 3);
      const int64_t section_t = mrope_section_val[0];
      const int64_t section_h = mrope_section_val[1];
      const int64_t section_w = mrope_section_val[2];
      const int64_t p_stride0 = positions.stride(0);
      auto cache_pos = [=](int64_t token) -> MropeCosSinRow<scalar_t> {
        return {
            cache_base + pos_ptr[0 * p_stride0 + token] * rotary_dim,
            cache_base + pos_ptr[1 * p_stride0 + token] * rotary_dim,
            cache_base + pos_ptr[2 * p_stride0 + token] * rotary_dim,
            section_t,
            section_h,
            section_w,
            mrope_interleaved};
      };
      if (is_neox) {
        rotary_embedding_kernel_impl<scalar_t, RotaryMode::Neox, true>(q_ptr, k_ptr, q_ptr, k_ptr, p, cache_pos);
      } else {
        rotary_embedding_kernel_impl<scalar_t, RotaryMode::Interleaved, true>(q_ptr, k_ptr, q_ptr, k_ptr, p, cache_pos);
      }
    } else {  // positions.dim() == 1
      auto cache_pos = [cache_base, pos_ptr, rotary_dim](int64_t token) -> const scalar_t* {
        return cache_base + pos_ptr[token] * rotary_dim;
      };

      if (is_neox) {
        rotary_embedding_kernel_impl<scalar_t, RotaryMode::Neox, true>(q_ptr, k_ptr, q_ptr, k_ptr, p, cache_pos);
      } else {
        rotary_embedding_kernel_impl<scalar_t, RotaryMode::Interleaved, true>(q_ptr, k_ptr, q_ptr, k_ptr, p, cache_pos);
      }
    }
  });
}

// query:     [batch_size, num_q_heads, rope_dim] or [batch_size, rope_dim]
// key:       [batch_size, num_k_heads, rope_dim] optional
// freqs_cis: [max_seq_len, rope_dim] float32 (interleaved cos/sin)
// positions: [batch_size] int32 or int64
void apply_rotary_emb_cpu(
    at::Tensor& query,
    std::optional<at::Tensor> key,
    const at::Tensor& freqs_cis,
    const at::Tensor& positions,
    const bool inverse) {
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(query);
  CHECK_INPUT(freqs_cis);
  CHECK_INPUT(positions);

  const auto input_dim = query.dim();
  const auto input_dtype = query.scalar_type();
  const int64_t batch_size = query.size(0);
  const int64_t rotary_dim = query.size(-1);
  TORCH_CHECK(input_dim == 2 || input_dim == 3);
  TORCH_CHECK(rotary_dim % 2 == 0, "rotary_dim must be even");
  if (key.has_value()) {
    CHECK_EQ(key->dim(), input_dim);
    CHECK_EQ(key->scalar_type(), input_dtype);
    CHECK_EQ(key->size(0), batch_size);
    CHECK_EQ(key->size(-1), rotary_dim);
  }

  CHECK_DIM(1, positions);
  CHECK_EQ(positions.size(0), batch_size);
  CHECK_DIM(2, freqs_cis);
  CHECK_EQ(freqs_cis.size(1), rotary_dim);
  CHECK_EQ(freqs_cis.scalar_type(), at::kFloat);

  const RopeParams p{query, key, rotary_dim};
  const float* freqs_ptr = freqs_cis.const_data_ptr<float>();

  AT_DISPATCH_REDUCED_FLOATING_TYPES(input_dtype, "apply_rotary_emb_cpu", [&] {
    scalar_t* q_ptr = query.data_ptr<scalar_t>();
    scalar_t* k_ptr = key.has_value() ? key->data_ptr<scalar_t>() : nullptr;
    AT_DISPATCH_INDEX_TYPES(positions.scalar_type(), "apply_rotary_emb_cpu_index", [&] {
      const index_t* pos_ptr = positions.const_data_ptr<index_t>();
      auto cache_pos = [=](int64_t token) -> SplitCosSinRow<float> {
        const float* freqs_row = freqs_ptr + pos_ptr[token] * rotary_dim;
        return {freqs_row, freqs_row + 1, 2, 2, inverse};
      };
      rotary_embedding_kernel_impl<scalar_t, RotaryMode::Interleaved, true>(q_ptr, k_ptr, q_ptr, k_ptr, p, cache_pos);
    });
  });
}

namespace {

template <typename scalar_t>
inline void rmsnorm_row_inplace(scalar_t* __restrict__ row, const float* __restrict__ weight, int64_t dim, float eps) {
  using fVec = at::vec::Vectorized<float>;
  constexpr int64_t kFVec = fVec::size();

  fVec sum_v(0.0f);
  int64_t d = 0;
  if constexpr (std::is_same_v<scalar_t, float>) {
#pragma GCC unroll 4
    for (; d + kFVec <= dim; d += kFVec) {
      fVec x = fVec::loadu(row + d);
      sum_v = at::vec::fmadd(x, x, sum_v);
    }
  } else if constexpr (is_reduced_floating_point_v<scalar_t>) {
    constexpr int64_t kBVec = 2 * kFVec;
#pragma GCC unroll 4
    for (; d + kBVec <= dim; d += kBVec) {
      auto [x0, x1] = load_float_vec2(row + d);
      sum_v = at::vec::fmadd(x0, x0, sum_v);
      sum_v = at::vec::fmadd(x1, x1, sum_v);
    }
  }
  double ss = static_cast<double>(vec_reduce_sum(sum_v));
  for (; d < dim; ++d) {
    const float v = static_cast<float>(row[d]);
    ss += static_cast<double>(v) * static_cast<double>(v);
  }
  const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(dim)) + eps);
  const fVec inv_v(inv_rms);

  d = 0;
  if constexpr (std::is_same_v<scalar_t, float>) {
#pragma GCC unroll 4
    for (; d + kFVec <= dim; d += kFVec) {
      (fVec::loadu(row + d) * inv_v * fVec::loadu(weight + d)).store(row + d);
    }
  } else if constexpr (is_reduced_floating_point_v<scalar_t>) {
    constexpr int64_t kBVec = 2 * kFVec;
#pragma GCC unroll 4
    for (; d + kBVec <= dim; d += kBVec) {
      auto [x0, x1] = load_float_vec2(row + d);
      x0 = x0 * inv_v * fVec::loadu(weight + d);
      x1 = x1 * inv_v * fVec::loadu(weight + d + kFVec);
      store_float_vec2(row + d, x0, x1);
    }
  }
  for (; d < dim; ++d) {
    row[d] = static_cast<scalar_t>(static_cast<float>(row[d]) * inv_rms * weight[d]);
  }
}

template <typename scalar_t>
inline void rope_interleaved_row_inplace(
    scalar_t* __restrict__ r_ptr, const float* __restrict__ f_row, int64_t rope_dim, bool inverse) {
  if constexpr (is_reduced_floating_point_v<scalar_t>) {
    SplitCosSinRow<float> cache{f_row, f_row + 1, 2, 2, inverse};
    RotaryEmbedInternal<scalar_t, RotaryMode::Interleaved>::apply(r_ptr, r_ptr, cache, static_cast<int>(rope_dim));
  } else {
    using fVec = at::vec::Vectorized<float>;
    constexpr int64_t kPairVec = 2 * fVec::size();
    int64_t d = 0;
    if constexpr (std::is_same_v<scalar_t, float>) {
#pragma GCC unroll 4
      for (; d + kPairVec <= rope_dim; d += kPairVec) {
        auto [x, y] = at::vec::deinterleave2(fVec::loadu(r_ptr + d), fVec::loadu(r_ptr + d + fVec::size()));
        auto [c, s] = at::vec::deinterleave2(fVec::loadu(f_row + d), fVec::loadu(f_row + d + fVec::size()));
        if (inverse) {
          s = s.neg();
        }
        auto [o0, o1] = at::vec::interleave2(x * c - y * s, y * c + x * s);
        o0.store(r_ptr + d);
        o1.store(r_ptr + d + fVec::size());
      }
    }
    for (; d < rope_dim; d += 2) {
      const float x = static_cast<float>(r_ptr[d]);
      const float y = static_cast<float>(r_ptr[d + 1]);
      const float c = f_row[d];
      const float s = inverse ? -f_row[d + 1] : f_row[d + 1];
      r_ptr[d] = static_cast<scalar_t>(x * c - y * s);
      r_ptr[d + 1] = static_cast<scalar_t>(y * c + x * s);
    }
  }
}

template <typename scalar_t, typename index_t>
void rmsnorm_rope_kernel_impl(
    scalar_t* __restrict__ data_ptr,
    const float* __restrict__ w_ptr,
    const float* __restrict__ freqs_ptr,
    const index_t* __restrict__ pos_ptr,
    int64_t B,
    int64_t H,
    int64_t stride_b,
    int64_t stride_h,
    int64_t norm_dim,
    int64_t rope_offset,
    int64_t rope_dim,
    float eps,
    bool inverse) {
  at::parallel_for(0, B * H, 0, [&](int64_t begin, int64_t end) {
    for (int64_t idx = begin; idx < end; ++idx) {
      const int64_t b = idx / H;
      const int64_t h = idx % H;
      scalar_t* row = data_ptr + b * stride_b + h * stride_h;
      if (w_ptr) {
        rmsnorm_row_inplace(row, w_ptr, norm_dim, eps);
      }
      rope_interleaved_row_inplace(row + rope_offset, freqs_ptr + pos_ptr[b] * rope_dim, rope_dim, inverse);
    }
  });
}

}  // anonymous namespace

void rmsnorm_rope_cpu(
    at::Tensor& input,
    const std::optional<at::Tensor>& weight,
    const at::Tensor& freqs_cis,
    const at::Tensor& positions,
    std::optional<double> eps,
    bool inverse) {
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(input);
  CHECK_INPUT(positions);
  TORCH_CHECK(input.dim() == 2 || input.dim() == 3, "input must be 2D or 3D");

  const int64_t B = input.size(0);
  const int64_t H = (input.dim() == 3) ? input.size(1) : 1;
  const int64_t D = input.size(-1);
  if (B * H == 0) {
    return;
  }

  at::Tensor freqs_real = freqs_cis.is_complex() ? at::view_as_real(freqs_cis).flatten(-2).to(at::kFloat).contiguous()
                                                 : freqs_cis.to(at::kFloat).contiguous();
  CHECK_DIM(2, freqs_real);
  const int64_t rope_dim = freqs_real.size(1);
  TORCH_CHECK(rope_dim % 2 == 0 && rope_dim <= D, "invalid rope_dim");
  CHECK_DIM(1, positions);
  CHECK_EQ(positions.size(0), B);

  int64_t norm_dim = 0;
  at::Tensor weight_f;
  const float* w_ptr = nullptr;
  if (weight.has_value()) {
    norm_dim = weight->numel();
    TORCH_CHECK(norm_dim == D || norm_dim == D - rope_dim, "invalid norm weight size");
    weight_f = weight->to(at::kFloat).contiguous();
    w_ptr = weight_f.const_data_ptr<float>();
  }

  const float eps_f = static_cast<float>(eps.value_or(1e-6));
  const float* freqs_ptr = freqs_real.const_data_ptr<float>();
  const int64_t stride_b = input.stride(0);
  const int64_t stride_h = (input.dim() == 3) ? input.stride(1) : D;
  const int64_t rope_offset = D - rope_dim;

  AT_DISPATCH_FLOATING_TYPES_AND2(at::kBFloat16, at::kHalf, input.scalar_type(), "rmsnorm_rope_cpu", [&] {
    AT_DISPATCH_INDEX_TYPES(positions.scalar_type(), "rmsnorm_rope_cpu_index", [&] {
      rmsnorm_rope_kernel_impl<scalar_t, index_t>(
          input.data_ptr<scalar_t>(),
          w_ptr,
          freqs_ptr,
          positions.const_data_ptr<index_t>(),
          B,
          H,
          stride_b,
          stride_h,
          norm_dim,
          rope_offset,
          rope_dim,
          eps_f,
          inverse);
    });
  });
}
