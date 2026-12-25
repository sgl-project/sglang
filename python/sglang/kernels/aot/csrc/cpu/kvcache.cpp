#include "common.h"
#include "kv_quant.h"
#include "vec.h"
#include "workspace.h"

namespace {

template <typename scalar_t>
inline void copy_stub(scalar_t* __restrict__ dst, const scalar_t* __restrict__ src, int size) {
  int d = 0;
#if defined(CPU_CAPABILITY_AVX512)
  using Vec = at::vec::Vectorized<scalar_t>;
  constexpr int kVecSize = Vec::size();

  for (; d <= size - kVecSize; d += kVecSize) {
    Vec data = Vec::loadu(src + d);
    data.store(dst + d);
  }
#endif
  for (; d < size; ++d) {
    dst[d] = src[d];
  }
}

template <typename scalar_t, typename index_t>
void store_cache_kernel_impl(
    const scalar_t* __restrict__ k,
    const scalar_t* __restrict__ v,
    scalar_t* __restrict__ k_cache,
    scalar_t* __restrict__ v_cache,
    const index_t* __restrict__ indices,
    int64_t batch_size,
    int64_t num_pages,
    int64_t row_dim,
    int64_t k_stride,
    int64_t v_stride,
    int64_t kc_stride,
    int64_t vc_stride) {
  at::parallel_for(0, batch_size, 0, [&](int64_t begin, int64_t end) {
    for (int64_t bs = begin; bs < end; ++bs) {
      const int64_t idx = static_cast<int64_t>(indices[bs]);
      const scalar_t* k_ptr = k + bs * k_stride;
      const scalar_t* v_ptr = v + bs * v_stride;
      scalar_t* kc_ptr = k_cache + idx * kc_stride;
      scalar_t* vc_ptr = v_cache + idx * vc_stride;
      copy_stub(kc_ptr, k_ptr, row_dim);
      copy_stub(vc_ptr, v_ptr, row_dim);
    }
  });
}

}  // anonymous namespace

// check tensor last two dimensions are contiguous
#define CHECK_LAST2_DIM_CONTIGUOUS(x, ndim)                                                 \
  do {                                                                                      \
    const auto& _x = (x);                                                                   \
    const auto _ndim = _x.dim();                                                            \
    const auto _strides = _x.strides();                                                     \
    const auto _sizes = _x.sizes();                                                         \
    TORCH_CHECK(_ndim == ndim, #x " must have " #ndim " dimensions");                       \
    TORCH_CHECK(                                                                            \
        _ndim >= 2 && _strides[_ndim - 1] == 1 && _strides[_ndim - 2] == _sizes[_ndim - 1], \
        #x " must be contiguous at the last two dimensions");                               \
  } while (0)

// [NB]: store_cache takes 3 dimension tensors,
//   This is to avoid the overhead of creating a new TensorImpl
//   from .view(-1, row_dim)
//
//   k       : [batch_size, num_heads, head_size] -> [batch_size, row_dim]
//   v       : [batch_size, num_heads, head_size] -> [batch_size, row_dim]
//   k_cache : [num_pages, num_heads, head_size] -> [num_pages, row_dim]
//   v_cache : [num_pages, num_heads, head_size] -> [num_pages, row_dim]
//   indices : [batch_size]
//
void store_cache_cpu(
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& k_cache,
    const at::Tensor& v_cache,
    const at::Tensor& indices,
    std::optional<int64_t> row_dim) {
  CHECK_LAST2_DIM_CONTIGUOUS(k, 3);
  CHECK_LAST2_DIM_CONTIGUOUS(v, 3);
  CHECK_LAST2_DIM_CONTIGUOUS(k_cache, 3);
  CHECK_LAST2_DIM_CONTIGUOUS(v_cache, 3);
  CHECK_INPUT(indices);

  int64_t batch_size = k.size(0);
  int64_t num_heads = k.size(1);
  int64_t head_size = k.size(2);
  int64_t num_pages = k_cache.size(0);
  int64_t row_dim_value = num_heads * head_size;
  if (row_dim.has_value()) {
    CHECK_EQ(row_dim.value(), row_dim_value);
  }
  CHECK_EQ(indices.size(0), batch_size);

  // strides: batch dimension (dim 0) stride in elements
  int64_t k_stride = k.stride(0);
  int64_t v_stride = v.stride(0);
  int64_t kc_stride = k_cache.stride(0);
  int64_t vc_stride = v_cache.stride(0);

  const auto dtype = k.scalar_type();
  TORCH_CHECK(
      dtype == v.scalar_type() && dtype == k_cache.scalar_type() && dtype == v_cache.scalar_type(),
      "store_cache_cpu: input tensors must have the same dtype");
  const auto index_dtype = indices.scalar_type();
  TORCH_CHECK(index_dtype == at::kLong || index_dtype == at::kInt, "indices must be int64 or int32");

  // dtype : [bfloat16, float16, uint8] for fp8 KV stored as uint8
  // index_dtype : [int64, int32]
  AT_DISPATCH_REDUCED_FLOATING_TYPES_AND(at::ScalarType::Byte, dtype, "store_cache_cpu", [&] {
    AT_DISPATCH_INDEX_TYPES(index_dtype, "store_cache_cpu_index", [&] {
      store_cache_kernel_impl<scalar_t, index_t>(
          k.data_ptr<scalar_t>(),
          v.data_ptr<scalar_t>(),
          k_cache.data_ptr<scalar_t>(),
          v_cache.data_ptr<scalar_t>(),
          indices.data_ptr<index_t>(),
          batch_size,
          num_pages,
          row_dim_value,
          k_stride,
          v_stride,
          kc_stride,
          vc_stride);
    });
  });
}

// CPU counterpart of the Triton kernel `copy_all_layer_kv_cache_tiled`:
// for every K/V buffer b, copy the slot rows `src_loc` to `tgt_loc`:
//   buf_b[tgt_loc[i], :] = buf_b[src_loc[i], :]  for i in [0, num_locs)
//
//   data_ptrs : [2 * layer_num] uint64; base address of each K/V buffer
//   strides   : [2 * layer_num] int64; bytes per slot row of each buffer
//   tgt_loc   : [num_locs] int64/int32 slot indices
//   src_loc   : [num_locs] int64/int32 slot indices
//
// Like the Triton kernel, the copy is safe when tgt_loc and src_loc overlap
// arbitrarily: all source rows of a buffer are staged before any target row
// of that buffer is written (gather then scatter).
void copy_all_layer_kv_cache_cpu(
    const at::Tensor& data_ptrs, const at::Tensor& strides, const at::Tensor& tgt_loc, const at::Tensor& src_loc) {
  CHECK_INPUT(data_ptrs);
  CHECK_INPUT(strides);
  CHECK_INPUT(tgt_loc);
  CHECK_INPUT(src_loc);
  CHECK_EQ(data_ptrs.scalar_type(), at::kUInt64);
  CHECK_EQ(strides.scalar_type(), at::kLong);
  CHECK_EQ(tgt_loc.scalar_type(), src_loc.scalar_type());

  int64_t num_bufs = data_ptrs.numel();
  CHECK_EQ(strides.numel(), num_bufs);
  int64_t num_locs = tgt_loc.numel();
  CHECK_EQ(src_loc.numel(), num_locs);
  if (num_bufs == 0 || num_locs == 0) {
    return;
  }

  const uint64_t* __restrict__ ptrs = reinterpret_cast<const uint64_t*>(data_ptrs.data_ptr());
  const int64_t* __restrict__ stride_ptr = strides.data_ptr<int64_t>();

  int64_t max_stride = 0;
  for (int64_t b = 0; b < num_bufs; ++b) {
    max_stride = std::max(max_stride, stride_ptr[b]);
  }
  const int64_t num_threads = std::max<int64_t>(1, at::get_num_threads());
  const int64_t thread_bytes = num_locs * max_stride;
  at::Tensor staging_buf = at::empty({num_threads, thread_bytes}, at::TensorOptions().dtype(at::kByte));
  uint8_t* staging_base = staging_buf.data_ptr<uint8_t>();

  AT_DISPATCH_INDEX_TYPES(tgt_loc.scalar_type(), "copy_all_layer_kv_cache_cpu", [&] {
    const index_t* __restrict__ tgt_ptr = tgt_loc.data_ptr<index_t>();
    const index_t* __restrict__ src_ptr = src_loc.data_ptr<index_t>();

    at::parallel_for(0, num_bufs, 0, [&](int64_t begin, int64_t end) {
      uint8_t* staging = staging_base + at::get_thread_num() * thread_bytes;
      for (int64_t b = begin; b < end; ++b) {
        uint8_t* base = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(ptrs[b]));
        const int64_t stride = stride_ptr[b];
        for (int64_t i = 0; i < num_locs; ++i) {
          std::memcpy(staging + i * stride, base + src_ptr[i] * stride, stride);
        }
        for (int64_t i = 0; i < num_locs; ++i) {
          std::memcpy(base + tgt_ptr[i] * stride, staging + i * stride, stride);
        }
      }
    });
  });
}

namespace {

using namespace sglang_cpu;

template <typename scalar_t>
inline void load_row_to_f32(float* __restrict__ dst, const scalar_t* __restrict__ src, int64_t dim) {
  if constexpr (std::is_same_v<scalar_t, float>) {
    std::memcpy(dst, src, static_cast<size_t>(dim) * sizeof(float));
  } else {
    at::vec::convert<scalar_t, float>(src, dst, dim);
  }
}

inline void rope_interleaved_f32_inplace(float* __restrict__ r_ptr, const float* __restrict__ f_row, int64_t rope_dim) {
  using fVec = at::vec::Vectorized<float>;
  constexpr int64_t kPairVec = 2 * fVec::size();
  int64_t d = 0;
  for (; d + kPairVec <= rope_dim; d += kPairVec) {
    auto [x, y] = at::vec::deinterleave2(fVec::loadu(r_ptr + d), fVec::loadu(r_ptr + d + fVec::size()));
    auto [c, s] = at::vec::deinterleave2(fVec::loadu(f_row + d), fVec::loadu(f_row + d + fVec::size()));
    auto [o0, o1] = at::vec::interleave2(x * c - y * s, y * c + x * s);
    o0.store(r_ptr + d);
    o1.store(r_ptr + d + fVec::size());
  }
  for (; d < rope_dim; d += 2) {
    const float x = r_ptr[d];
    const float y = r_ptr[d + 1];
    const float c = f_row[d];
    const float s = f_row[d + 1];
    r_ptr[d] = x * c - y * s;
    r_ptr[d + 1] = y * c + x * s;
  }
}

template <typename scalar_t>
inline void rope_tail_inplace_reduced(scalar_t* __restrict__ r_ptr, const float* __restrict__ f_row, int64_t rope_dim) {
  using fVec = at::vec::Vectorized<float>;
  constexpr int64_t kPairVec = 2 * fVec::size();
  int64_t d = 0;
  if constexpr (is_reduced_floating_point_v<scalar_t>) {
    for (; d + kPairVec <= rope_dim; d += kPairVec) {
      auto [xy0, xy1] = load_float_vec2(r_ptr + d);
      auto [x, y] = at::vec::deinterleave2(xy0, xy1);
      auto [f0, f1] = load_float_vec2(f_row + d);
      auto [c, s] = at::vec::deinterleave2(f0, f1);
      std::tie(xy0, xy1) = at::vec::interleave2(x * c - y * s, y * c + x * s);
      store_float_vec2(r_ptr + d, xy0, xy1);
    }
  }
  for (; d < rope_dim; d += 2) {
    const float x = static_cast<float>(r_ptr[d]);
    const float y = static_cast<float>(r_ptr[d + 1]);
    const float c = f_row[d];
    const float s = f_row[d + 1];
    r_ptr[d] = static_cast<scalar_t>(x * c - y * s);
    r_ptr[d + 1] = static_cast<scalar_t>(y * c + x * s);
  }
}

template <typename scalar_t>
void store_fp4_index_k_impl(
    const scalar_t* __restrict__ in_ptr,
    uint8_t* __restrict__ cache_ptr,
    const int64_t* __restrict__ loc_ptr,
    int64_t N,
    int64_t page_size,
    int64_t row_bytes,
    int64_t max_pages) {
  at::parallel_for(0, N, 0, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      const int64_t slot = loc_ptr[i];
      if (slot < 0) {
        continue;
      }
      const int64_t page = slot / page_size;
      const int64_t off = slot % page_size;
      if (page >= max_pages) {
        continue;
      }
      const scalar_t* src = in_ptr + i * 128;
      uint8_t* dst_payload = cache_ptr + page * row_bytes + off * 64;
      uint8_t* dst_scale = cache_ptr + page * row_bytes + page_size * 64 + off * 4;

      for (int64_t blk = 0; blk < 4; ++blk) {
        const scalar_t* blk_src = src + blk * 32;
        uint8_t* blk_dst = dst_payload + blk * 16;
#if defined(CPU_CAPABILITY_AVX512)
        alignas(64) float tmp[32];
        load_row_to_f32(tmp, blk_src, 32);
        __m512 v0 = _mm512_load_ps(tmp);
        __m512 v1 = _mm512_load_ps(tmp + 16);
        const __m512 sign_mask = _mm512_set1_ps(-0.0f);
        const float amax = std::max(
            std::ldexp(1.0f, -126),
            _mm512_reduce_max_ps(_mm512_max_ps(_mm512_andnot_ps(sign_mask, v0), _mm512_andnot_ps(sign_mask, v1))));
        int32_t exp_i = static_cast<int32_t>(std::ceil(std::log2(amax / 6.0f))) + 127;
        exp_i = std::clamp(exp_i, 0, 254);
        const uint8_t exp_u8 = static_cast<uint8_t>(exp_i);
        dst_scale[blk] = exp_u8;
        const __m512 inv_v = _mm512_set1_ps(1.0f / ue8m0_to_float(exp_u8));
        pack_e2m1_32_avx512(blk_dst, _mm512_mul_ps(v0, inv_v), _mm512_mul_ps(v1, inv_v));
#else
        float amax = std::ldexp(1.0f, -126);
        for (int64_t k = 0; k < 32; ++k) {
          amax = std::max(amax, std::abs(static_cast<float>(blk_src[k])));
        }
        int32_t exp_i = static_cast<int32_t>(std::ceil(std::log2(amax / 6.0f))) + 127;
        exp_i = std::clamp(exp_i, 0, 254);
        const uint8_t exp_u8 = static_cast<uint8_t>(exp_i);
        dst_scale[blk] = exp_u8;
        const float inv_scale = 1.0f / ue8m0_to_float(exp_u8);
        for (int64_t b = 0; b < 16; ++b) {
          const float v0 = static_cast<float>(blk_src[2 * b]) * inv_scale;
          const float v1 = static_cast<float>(blk_src[2 * b + 1]) * inv_scale;
          blk_dst[b] = encode_e2m1_nibble(v0) | (encode_e2m1_nibble(v1) << 4);
        }
#endif
      }
    }
  });
}

template <typename scalar_t>
void store_paged_kv_impl(
    const scalar_t* __restrict__ in_ptr,
    int64_t in_stride0,
    uint8_t* __restrict__ cache_ptr,
    int64_t page_bytes,
    int64_t max_pages,
    const int64_t* __restrict__ loc_ptr,
    const float* __restrict__ freqs_ptr,
    int64_t rope_dim,
    int64_t N,
    int64_t page_size,
    const PagedKVAddr& addr) {
  at::parallel_for(0, N, 0, [&](int64_t begin, int64_t end) {
    alignas(64) float row_f32[512];
    for (int64_t i = begin; i < end; ++i) {
      const int64_t slot = loc_ptr[i];
      if (slot < 0) {
        continue;
      }
      const int64_t page = slot / page_size;
      const int64_t off = slot % page_size;
      if (page >= max_pages) {
        continue;
      }
      load_row_to_f32(row_f32, in_ptr + i * in_stride0, 512);
      if (freqs_ptr != nullptr && rope_dim > 0) {
        rope_interleaved_f32_inplace(row_f32 + (512 - rope_dim), freqs_ptr + i * rope_dim, rope_dim);
      }
      uint8_t* page_ptr = cache_ptr + page * page_bytes;
      uint8_t* data_row = page_ptr + off * addr.data_stride;
      uint8_t* scale_row = page_ptr + addr.scale_base + off * addr.scale_stride;
      if (addr.is_fp4) {
        store_row_v41_fp4_512(row_f32, data_row, scale_row);
      } else {
        store_row_mxfp8_512(row_f32, data_row, scale_row);
      }
    }
  });
}

template <typename scalar_t>
void rmsnorm_rope_store_kv_impl(
    const scalar_t* __restrict__ kv_ptr,
    int64_t kv_stride0,
    const float* __restrict__ weight_ptr,
    float eps,
    const float* __restrict__ freqs_ptr,
    int64_t rope_dim,
    const int64_t* __restrict__ pos_ptr,
    const int64_t* __restrict__ loc_ptr,
    uint8_t* __restrict__ cache_ptr,
    int64_t page_bytes,
    int64_t max_pages,
    int64_t B,
    int64_t page_size,
    const PagedKVAddr& addr,
    scalar_t* __restrict__ q_ptr,
    int64_t q_heads,
    int64_t q_stride_b,
    int64_t q_stride_h) {
  using fVec = at::vec::Vectorized<float>;
  constexpr int64_t kFVec = fVec::size();

  at::parallel_for(0, B, 0, [&](int64_t begin, int64_t end) {
    alignas(64) float row_f32[512];
    for (int64_t b = begin; b < end; ++b) {
      const float* f_row = freqs_ptr + pos_ptr[b] * rope_dim;

      // Always rope query heads, even when out_loc < 0.
      if (q_ptr != nullptr && q_heads > 0) {
        scalar_t* qb = q_ptr + b * q_stride_b + (512 - rope_dim);
        for (int64_t h = 0; h < q_heads; ++h) {
          rope_tail_inplace_reduced(qb + h * q_stride_h, f_row, rope_dim);
        }
      }

      const int64_t slot = loc_ptr[b];
      if (slot < 0) {
        continue;
      }
      const int64_t page = slot / page_size;
      const int64_t off = slot % page_size;
      if (page >= max_pages) {
        continue;
      }

      load_row_to_f32(row_f32, kv_ptr + b * kv_stride0, 512);
      fVec sum_v(0.0f);
      for (int64_t d = 0; d < 512; d += kFVec) {
        fVec x = fVec::loadu(row_f32 + d);
        sum_v = at::vec::fmadd(x, x, sum_v);
      }
      const float inv_rms = 1.0f / std::sqrt(vec_reduce_sum(sum_v) * (1.0f / 512.0f) + eps);
      const fVec inv_v(inv_rms);
      for (int64_t d = 0; d < 512; d += kFVec) {
        (fVec::loadu(row_f32 + d) * inv_v * fVec::loadu(weight_ptr + d)).store(row_f32 + d);
      }

      rope_interleaved_f32_inplace(row_f32 + (512 - rope_dim), f_row, rope_dim);

      uint8_t* page_ptr = cache_ptr + page * page_bytes;
      uint8_t* data_row = page_ptr + off * addr.data_stride;
      uint8_t* scale_row = page_ptr + addr.scale_base + off * addr.scale_stride;
      if (addr.is_fp4) {
        store_row_v41_fp4_512(row_f32, data_row, scale_row);
      } else {
        store_row_mxfp8_512(row_f32, data_row, scale_row);
      }
    }
  });
}

}  // anonymous namespace

void store_fp4_index_k_cpu(const at::Tensor& input, at::Tensor& cache, const at::Tensor& loc, int64_t page_size) {
  CHECK_DIM(2, input);
  CHECK_DIM(2, cache);
  CHECK_EQ(input.size(1), 128);
  TORCH_CHECK(cache.scalar_type() == at::kByte, "cache must be uint8");
  TORCH_CHECK(page_size > 0, "store_fp4_index_k_cpu: page_size must be positive");
  const int64_t N = input.size(0);
  if (N == 0) {
    return;
  }

  at::Tensor in_c = input.is_contiguous() ? input : input.contiguous();
  at::Tensor loc_i64 = (loc.scalar_type() == at::kLong && loc.is_contiguous()) ? loc : loc.to(at::kLong).contiguous();
  CHECK_EQ(loc_i64.numel(), N);
  const int64_t* loc_ptr = loc_i64.const_data_ptr<int64_t>();
  uint8_t* cache_ptr = cache.data_ptr<uint8_t>();
  const int64_t row_bytes = cache.stride(0);
  const int64_t max_pages = cache.size(0);

  AT_DISPATCH_REDUCED_FLOATING_TYPES_AND(at::kFloat, in_c.scalar_type(), "store_fp4_index_k_cpu", [&] {
    store_fp4_index_k_impl<scalar_t>(
        in_c.const_data_ptr<scalar_t>(), cache_ptr, loc_ptr, N, page_size, row_bytes, max_pages);
  });
}

at::Tensor gather_dequant_fp4_index_k_cpu(const at::Tensor& cache, const at::Tensor& slots, int64_t page_size) {
  CHECK_DIM(2, cache);
  TORCH_CHECK(cache.scalar_type() == at::kByte, "cache must be uint8");
  TORCH_CHECK(page_size > 0, "gather_dequant_fp4_index_k_cpu: page_size must be positive");
  at::Tensor slots_i64 =
      (slots.scalar_type() == at::kLong && slots.is_contiguous()) ? slots : slots.to(at::kLong).contiguous();
  const int64_t N = slots_i64.numel();
  at::Tensor out = at::empty({N, 128}, cache.options().dtype(at::kBFloat16));
  if (N == 0) {
    return out;
  }

  const uint8_t* cache_ptr = cache.const_data_ptr<uint8_t>();
  const int64_t row_bytes = cache.stride(0);
  const int64_t max_pages = cache.size(0);
  const int64_t* slot_ptr = slots_i64.const_data_ptr<int64_t>();
  at::BFloat16* out_ptr = out.data_ptr<at::BFloat16>();

  at::parallel_for(0, N, 0, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      const int64_t slot = slot_ptr[i];
      at::BFloat16* dst = out_ptr + i * 128;
      if (slot < 0 || (slot / page_size) >= max_pages) {
        std::fill(dst, dst + 128, static_cast<at::BFloat16>(0.0f));
        continue;
      }
      const int64_t page = slot / page_size;
      const int64_t off = slot % page_size;
      const uint8_t* src_payload = cache_ptr + page * row_bytes + off * 64;
      const uint8_t* src_scale = cache_ptr + page * row_bytes + page_size * 64 + off * 4;
      for (int64_t blk = 0; blk < 4; ++blk) {
        const uint8_t* blk_src = src_payload + blk * 16;
        at::BFloat16* blk_dst = dst + blk * 32;
#if defined(CPU_CAPABILITY_AVX512)
        __m512i bf = dequant_mxfp4_32_to_bf16_avx512(blk_src, src_scale[blk]);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(blk_dst), bf);
#else
        const float scale = ue8m0_to_float(src_scale[blk]);
        for (int64_t b = 0; b < 16; ++b) {
          const uint8_t byte_v = blk_src[b];
          blk_dst[2 * b] = static_cast<at::BFloat16>(decode_e2m1_nibble(byte_v) * scale);
          blk_dst[2 * b + 1] = static_cast<at::BFloat16>(decode_e2m1_nibble(byte_v >> 4) * scale);
        }
#endif
      }
    }
  });
  return out;
}

void store_paged_kv_cpu(
    const at::Tensor& input,
    at::Tensor& cache,
    const at::Tensor& indices,
    int64_t page_size,
    int64_t layout,
    const std::optional<at::Tensor>& freqs_cis) {
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(input);
  CHECK_DIM(2, input);
  CHECK_EQ(input.size(1), 512);
  CHECK_DIM(2, cache);
  TORCH_CHECK(cache.scalar_type() == at::kByte, "cache must be uint8");
  TORCH_CHECK(page_size > 0, "store_paged_kv_cpu: page_size must be positive");
  const int64_t N = input.size(0);
  if (N == 0) {
    return;
  }

  const auto addr = PagedKVAddr::from(layout, page_size);
  at::Tensor loc_i64 =
      (indices.scalar_type() == at::kLong && indices.is_contiguous()) ? indices : indices.to(at::kLong).contiguous();
  CHECK_EQ(loc_i64.numel(), N);

  at::Tensor freqs_real;
  const float* freqs_ptr = nullptr;
  int64_t rope_dim = 0;
  if (freqs_cis.has_value()) {
    const auto& fc = *freqs_cis;
    freqs_real = fc.is_complex()
                     ? at::view_as_real(fc).flatten(-2).to(at::kFloat).contiguous()
                     : ((fc.scalar_type() == at::kFloat && fc.is_contiguous()) ? fc : fc.to(at::kFloat).contiguous());
    CHECK_DIM(2, freqs_real);
    CHECK_EQ(freqs_real.size(0), N);
    rope_dim = freqs_real.size(1);
    TORCH_CHECK(rope_dim % 2 == 0 && rope_dim <= 512, "invalid rope_dim: ", rope_dim);
    freqs_ptr = freqs_real.const_data_ptr<float>();
  }

  AT_DISPATCH_REDUCED_FLOATING_TYPES_AND(at::kFloat, input.scalar_type(), "store_paged_kv_cpu", [&] {
    store_paged_kv_impl<scalar_t>(
        input.const_data_ptr<scalar_t>(),
        input.stride(0),
        cache.data_ptr<uint8_t>(),
        cache.stride(0),
        cache.size(0),
        loc_i64.const_data_ptr<int64_t>(),
        freqs_ptr,
        rope_dim,
        N,
        page_size,
        addr);
  });
}

void rmsnorm_rope_store_kv_cpu(
    const at::Tensor& kv,
    const at::Tensor& kv_weight,
    double eps,
    const at::Tensor& freqs_cis,
    const at::Tensor& positions,
    const at::Tensor& out_loc,
    at::Tensor& cache,
    int64_t page_size,
    int64_t layout,
    const std::optional<at::Tensor>& q) {
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(kv);
  CHECK_DIM(2, kv);
  CHECK_EQ(kv.size(1), 512);
  CHECK_EQ(kv_weight.numel(), 512);
  CHECK_DIM(2, cache);
  TORCH_CHECK(cache.scalar_type() == at::kByte, "cache must be uint8");
  TORCH_CHECK(page_size > 0, "rmsnorm_rope_store_kv_cpu: page_size must be positive");
  const int64_t B = kv.size(0);
  if (B == 0) {
    return;
  }

  const auto addr = PagedKVAddr::from(layout, page_size);
  at::Tensor weight_f = (kv_weight.scalar_type() == at::kFloat && kv_weight.is_contiguous())
                            ? kv_weight
                            : kv_weight.to(at::kFloat).contiguous();
  at::Tensor freqs_real =
      freqs_cis.is_complex()
          ? at::view_as_real(freqs_cis).flatten(-2).to(at::kFloat).contiguous()
          : ((freqs_cis.scalar_type() == at::kFloat && freqs_cis.is_contiguous()) ? freqs_cis
                                                                                  : freqs_cis.to(at::kFloat).contiguous());
  CHECK_DIM(2, freqs_real);
  const int64_t rope_dim = freqs_real.size(1);
  TORCH_CHECK(rope_dim % 2 == 0 && rope_dim <= 512, "invalid rope_dim: ", rope_dim);

  at::Tensor pos_i64 = (positions.scalar_type() == at::kLong && positions.is_contiguous())
                           ? positions
                           : positions.to(at::kLong).contiguous();
  at::Tensor loc_i64 = (out_loc.scalar_type() == at::kLong && out_loc.is_contiguous())
                           ? out_loc
                           : out_loc.to(at::kLong).contiguous();
  CHECK_EQ(pos_i64.numel(), B);
  CHECK_EQ(loc_i64.numel(), B);

  int64_t q_heads = 0;
  int64_t q_stride_b = 0;
  int64_t q_stride_h = 0;
  if (q.has_value()) {
    const auto& q_ref = *q;
    CHECK_LAST_DIM_CONTIGUOUS_INPUT(q_ref);
    CHECK_DIM(3, q_ref);
    CHECK_EQ(q_ref.size(0), B);
    CHECK_EQ(q_ref.size(2), 512);
    CHECK_EQ(q_ref.scalar_type(), kv.scalar_type());
    q_heads = q_ref.size(1);
    q_stride_b = q_ref.stride(0);
    q_stride_h = q_ref.stride(1);
  }

  AT_DISPATCH_REDUCED_FLOATING_TYPES_AND(at::kFloat, kv.scalar_type(), "rmsnorm_rope_store_kv_cpu", [&] {
    scalar_t* q_ptr = q.has_value() ? q->data_ptr<scalar_t>() : nullptr;
    rmsnorm_rope_store_kv_impl<scalar_t>(
        kv.const_data_ptr<scalar_t>(),
        kv.stride(0),
        weight_f.const_data_ptr<float>(),
        static_cast<float>(eps),
        freqs_real.const_data_ptr<float>(),
        rope_dim,
        pos_i64.const_data_ptr<int64_t>(),
        loc_i64.const_data_ptr<int64_t>(),
        cache.data_ptr<uint8_t>(),
        cache.stride(0),
        cache.size(0),
        B,
        page_size,
        addr,
        q_ptr,
        q_heads,
        q_stride_b,
        q_stride_h);
  });
}

namespace {

inline void fake_quant_fp4_row_f32(float* __restrict__ v, int64_t D, bool compressed_kv) {
  const auto& e4m3_lut = e4m3_to_f32_lut();
  static constexpr float kE2M1Lut[16] = {
      0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  constexpr float kAmaxFloor = 6.0f * 1.1754943508222875e-38f;
  constexpr float kMinE4M3Scale = 1.0f / 512.0f;

#if defined(CPU_CAPABILITY_AVX512)
  const __m512 sign_mask = _mm512_set1_ps(-0.0f);
  static const __m512 kLutV = _mm512_setr_ps(
      0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f);

  if (compressed_kv) {
    // Per-16 E4M3 scale
    for (int64_t d = 0; d < D; d += 16) {
      __m512 x = _mm512_loadu_ps(v + d);
      const float amax = _mm512_reduce_max_ps(_mm512_andnot_ps(sign_mask, x));
      const at::Float8_e4m3fn s_fp8(std::clamp(amax * (1.0f / 6.0f), kMinE4M3Scale, 448.0f));
      const float s = e4m3_lut[s_fp8.x];
      const __m512 sv = _mm512_set1_ps(s);
      __m512i codes = encode_e2m1_16_avx512(_mm512_div_ps(x, sv));
      _mm512_storeu_ps(v + d, _mm512_mul_ps(_mm512_permutexvar_ps(codes, kLutV), sv));
    }
  } else {
    // Per-32 UE8M0 scale
    for (int64_t d = 0; d < D; d += 32) {
      __m512 x0 = _mm512_loadu_ps(v + d);
      __m512 x1 = _mm512_loadu_ps(v + d + 16);
      const float amax = std::max(
          kAmaxFloor,
          _mm512_reduce_max_ps(_mm512_max_ps(_mm512_andnot_ps(sign_mask, x0), _mm512_andnot_ps(sign_mask, x1))));
      const float raw = amax * (1.0f / 6.0f);
      uint32_t bits;
      std::memcpy(&bits, &raw, sizeof(bits));
      int32_t expo = static_cast<int32_t>((bits >> 23) & 0xFFu) + static_cast<int32_t>((bits & 0x7FFFFFu) != 0);
      expo = std::clamp<int32_t>(expo, 1, 254);
      const float s = ue8m0_to_float(static_cast<uint8_t>(expo));
      const float inv_s = inv_ue8m0_to_float(static_cast<uint8_t>(expo));
      const __m512 sv = _mm512_set1_ps(s);
      const __m512 isv = _mm512_set1_ps(inv_s);
      __m512i c0 = encode_e2m1_16_avx512(_mm512_mul_ps(x0, isv));
      __m512i c1 = encode_e2m1_16_avx512(_mm512_mul_ps(x1, isv));
      _mm512_storeu_ps(v + d, _mm512_mul_ps(_mm512_permutexvar_ps(c0, kLutV), sv));
      _mm512_storeu_ps(v + d + 16, _mm512_mul_ps(_mm512_permutexvar_ps(c1, kLutV), sv));
    }
  }
#else
  const int64_t blk = compressed_kv ? 16 : 32;
  for (int64_t d = 0; d < D; d += blk) {
    float amax = 0.0f;
    for (int64_t i = 0; i < blk; ++i) amax = std::max(amax, std::abs(v[d + i]));
    float s;
    if (compressed_kv) {
      const at::Float8_e4m3fn s_fp8(std::clamp(amax * (1.0f / 6.0f), kMinE4M3Scale, 448.0f));
      s = e4m3_lut[s_fp8.x];
    } else {
      const float raw = std::max(amax, kAmaxFloor) * (1.0f / 6.0f);
      uint32_t bits;
      std::memcpy(&bits, &raw, sizeof(bits));
      int32_t expo = std::clamp<int32_t>(
          static_cast<int32_t>((bits >> 23) & 0xFFu) + static_cast<int32_t>((bits & 0x7FFFFFu) != 0), 1, 254);
      s = ue8m0_to_float(static_cast<uint8_t>(expo));
    }
    for (int64_t i = 0; i < blk; ++i) {
      v[d + i] = kE2M1Lut[encode_e2m1_nibble(v[d + i] / s)] * s;
    }
  }
#endif
}

template <typename scalar_t>
void rope_fake_quant_fp4_impl(
    scalar_t* __restrict__ out_ptr,
    const scalar_t* __restrict__ in_ptr,
    const float* __restrict__ freqs_ptr,
    const int64_t* __restrict__ pos_ptr,
    int64_t T,
    int64_t rows_per_tok,
    int64_t D,
    int64_t rope_dim,
    int64_t max_pos,
    bool compressed_kv) {
  const int64_t total_rows = T * rows_per_tok;
  constexpr int64_t kMaxStackD = 512;
  cpu::Workspace work_ws;
  float* work_ptr = nullptr;
  if (D > kMaxStackD) {
    const int64_t num_threads = std::max<int64_t>(1, at::get_num_threads());
    work_ptr = work_ws.alloc<float>(num_threads * D);
  }
  at::parallel_for(0, total_rows, 0, [&](int64_t begin, int64_t end) {
    alignas(64) float stack_buf[kMaxStackD];
    float* buf = (D > kMaxStackD) ? (work_ptr + at::get_thread_num() * D) : stack_buf;
    for (int64_t r = begin; r < end; ++r) {
      const int64_t t = r / rows_per_tok;
      const int64_t f_idx = (pos_ptr != nullptr) ? std::clamp<int64_t>(pos_ptr[t], 0, max_pos - 1) : t;
      load_row_to_f32(buf, in_ptr + r * D, D);
      rope_interleaved_f32_inplace(buf + (D - rope_dim), freqs_ptr + f_idx * rope_dim, rope_dim);
      // Match rope_tail's dtype rounding boundary before FP4 quantization
      if constexpr (is_reduced_floating_point_v<scalar_t>) {
        for (int64_t d = D - rope_dim; d < D; ++d) {
          buf[d] = static_cast<float>(static_cast<scalar_t>(buf[d]));
        }
      }
      fake_quant_fp4_row_f32(buf, D, compressed_kv);
      scalar_t* dst = out_ptr + r * D;
      int64_t d = 0;
      if constexpr (is_reduced_floating_point_v<scalar_t>) {
        using fVec = at::vec::Vectorized<float>;
        constexpr int64_t kBVec = 2 * fVec::size();
        for (; d + kBVec <= D; d += kBVec) {
          store_float_vec2(dst + d, fVec::loadu(buf + d), fVec::loadu(buf + d + fVec::size()));
        }
      }
      for (; d < D; ++d) {
        dst[d] = static_cast<scalar_t>(buf[d]);
      }
    }
  });
}

}  // anonymous namespace

at::Tensor rope_fake_quant_fp4_cpu(
    const at::Tensor& input,
    const at::Tensor& freqs_cis,
    int64_t rope_dim,
    bool compressed_kv,
    const std::optional<at::Tensor>& positions) {
  TORCH_CHECK(input.dim() >= 2, "input must be at least 2D");
  const int64_t T = input.size(0);
  const int64_t D = input.size(-1);
  const int64_t blk = compressed_kv ? 16 : 32;
  TORCH_CHECK(D % blk == 0, "last dim must be divisible by ", blk);
  TORCH_CHECK(rope_dim % 2 == 0 && rope_dim <= D, "invalid rope_dim: ", rope_dim);

  at::Tensor in_c = input.is_contiguous() ? input : input.contiguous();
  at::Tensor out = at::empty_like(in_c);
  if (in_c.numel() == 0) {
    return out;
  }

  at::Tensor freqs_real =
      freqs_cis.is_complex()
          ? at::view_as_real(freqs_cis).flatten(-2).to(at::kFloat).contiguous()
          : ((freqs_cis.scalar_type() == at::kFloat && freqs_cis.is_contiguous()) ? freqs_cis
                                                                                  : freqs_cis.to(at::kFloat).contiguous());
  CHECK_DIM(2, freqs_real);
  CHECK_EQ(freqs_real.size(1), rope_dim);
  const int64_t max_pos = freqs_real.size(0);

  at::Tensor pos_i64;
  const int64_t* pos_ptr = nullptr;
  if (positions.has_value()) {
    const auto& p = *positions;
    pos_i64 = (p.scalar_type() == at::kLong && p.is_contiguous()) ? p : p.to(at::kLong).contiguous();
    CHECK_EQ(pos_i64.numel(), T);
    pos_ptr = pos_i64.const_data_ptr<int64_t>();
  } else {
    CHECK_EQ(max_pos, T);
  }

  const int64_t rows_per_tok = in_c.numel() / (T * D);
  AT_DISPATCH_REDUCED_FLOATING_TYPES_AND(at::kFloat, in_c.scalar_type(), "rope_fake_quant_fp4_cpu", [&] {
    rope_fake_quant_fp4_impl<scalar_t>(
        out.data_ptr<scalar_t>(),
        in_c.const_data_ptr<scalar_t>(),
        freqs_real.const_data_ptr<float>(),
        pos_ptr,
        T,
        rows_per_tok,
        D,
        rope_dim,
        max_pos,
        compressed_kv);
  });
  return out;
}
