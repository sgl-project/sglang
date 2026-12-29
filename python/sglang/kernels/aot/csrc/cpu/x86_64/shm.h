#pragma once
#include <immintrin.h>

#include <cstring>

static inline void cpu_pause() {
  _mm_pause();
}

static inline void copy_bytes_range(void* __restrict__ to, const void* __restrict__ from, size_t n_bytes) {
  auto* dst = static_cast<char*>(to);
  const auto* src = static_cast<const char*>(from);
  size_t i = 0;
  // Unrolled 4x64B temporal AVX-512 copy keeps SHM writes resident in L3 for remote ranks.
  for (; i + 256 <= n_bytes; i += 256) {
    __m512i v0 = _mm512_loadu_si512(src + i);
    __m512i v1 = _mm512_loadu_si512(src + i + 64);
    __m512i v2 = _mm512_loadu_si512(src + i + 128);
    __m512i v3 = _mm512_loadu_si512(src + i + 192);
    _mm512_storeu_si512(dst + i, v0);
    _mm512_storeu_si512(dst + i + 64, v1);
    _mm512_storeu_si512(dst + i + 128, v2);
    _mm512_storeu_si512(dst + i + 192, v3);
  }
  for (; i + 64 <= n_bytes; i += 64) {
    _mm512_storeu_si512(dst + i, _mm512_loadu_si512(src + i));
  }
  if (i < n_bytes) {
    std::memcpy(dst + i, src + i, n_bytes - i);
  }
}

static inline __m512 cvt_bf16_to_fp32(const __m256i src) {
  auto y = _mm512_cvtepu16_epi32(src);
  return _mm512_castsi512_ps(_mm512_slli_epi32(y, 16));
}

static inline __m256i cvt_fp32_to_bf16(const __m512 src) {
#if defined(__AVX512BF16__)
  return reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(src));
#else
  __m512i value = _mm512_castps_si512(src);
  __m512i nan = _mm512_set1_epi32(0xffff);
  auto mask_value = _mm512_cmp_ps_mask(src, src, _CMP_ORD_Q);
  __m512i ones = _mm512_set1_epi32(0x1);
  __m512i vec_bias = _mm512_set1_epi32(0x7fff);
  auto t_value = _mm512_and_si512(_mm512_srli_epi32(value, 16), ones);
  t_value = _mm512_add_epi32(t_value, vec_bias);
  t_value = _mm512_add_epi32(t_value, value);
  t_value = _mm512_srli_epi32(t_value, 16);
  t_value = _mm512_mask_blend_epi32(mask_value, nan, t_value);
  return _mm512_cvtusepi32_epi16(t_value);
#endif
}

static inline __m512i cvt_fp32x2_to_bf16(const __m512 lo, const __m512 hi) {
#if defined(__AVX512BF16__)
  return reinterpret_cast<__m512i>(_mm512_cvtne2ps_pbh(hi, lo));
#else
  __m256i b_lo = cvt_fp32_to_bf16(lo);
  __m256i b_hi = cvt_fp32_to_bf16(hi);
  return _mm512_inserti64x4(_mm512_castsi256_si512(b_lo), b_hi, 1);
#endif
}

static inline __m512 cvt_fp16_to_fp32(const __m256i src) {
  return _mm512_cvtph_ps(src);
}

static inline __m256i cvt_fp32_to_fp16(const __m512 src) {
  return _mm512_cvtps_ph(src, (_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
}

template <bool HasSecondDst = false>
static inline void reduce_bf16_range(
    char* dst,
    char* __restrict__ dst2,
    const char* local_src,
    const char* const* peers,
    int num_peers,
    size_t byte_offset,
    size_t num_elements) {
  constexpr size_t kElemSize = 2;
  size_t i = byte_offset;
  const size_t end_64 = byte_offset + (num_elements & ~size_t{31}) * kElemSize;
  const size_t end_all = byte_offset + num_elements * kElemSize;

  if (num_peers == 1) {
    const char* __restrict__ p0 = peers[0];
    for (; i + 128 <= end_64; i += 128) {
      __m512i a0 = _mm512_loadu_si512(local_src + i);
      __m512i b0 = _mm512_loadu_si512(p0 + i);
      __m512i a1 = _mm512_loadu_si512(local_src + i + 64);
      __m512i b1 = _mm512_loadu_si512(p0 + i + 64);
      __m512 lo0 =
          _mm512_add_ps(cvt_bf16_to_fp32(_mm512_castsi512_si256(a0)), cvt_bf16_to_fp32(_mm512_castsi512_si256(b0)));
      __m512 hi0 = _mm512_add_ps(
          cvt_bf16_to_fp32(_mm512_extracti64x4_epi64(a0, 1)), cvt_bf16_to_fp32(_mm512_extracti64x4_epi64(b0, 1)));
      __m512 lo1 =
          _mm512_add_ps(cvt_bf16_to_fp32(_mm512_castsi512_si256(a1)), cvt_bf16_to_fp32(_mm512_castsi512_si256(b1)));
      __m512 hi1 = _mm512_add_ps(
          cvt_bf16_to_fp32(_mm512_extracti64x4_epi64(a1, 1)), cvt_bf16_to_fp32(_mm512_extracti64x4_epi64(b1, 1)));
      __m512i out0 = cvt_fp32x2_to_bf16(lo0, hi0);
      __m512i out1 = cvt_fp32x2_to_bf16(lo1, hi1);
      _mm512_storeu_si512(dst + i, out0);
      _mm512_storeu_si512(dst + i + 64, out1);
      if constexpr (HasSecondDst) {
        _mm512_storeu_si512(dst2 + i, out0);
        _mm512_storeu_si512(dst2 + i + 64, out1);
      }
    }
    for (; i < end_64; i += 64) {
      __m512i a = _mm512_loadu_si512(local_src + i);
      __m512i b = _mm512_loadu_si512(p0 + i);
      __m512 lo =
          _mm512_add_ps(cvt_bf16_to_fp32(_mm512_castsi512_si256(a)), cvt_bf16_to_fp32(_mm512_castsi512_si256(b)));
      __m512 hi = _mm512_add_ps(
          cvt_bf16_to_fp32(_mm512_extracti64x4_epi64(a, 1)), cvt_bf16_to_fp32(_mm512_extracti64x4_epi64(b, 1)));
      __m512i out = cvt_fp32x2_to_bf16(lo, hi);
      _mm512_storeu_si512(dst + i, out);
      if constexpr (HasSecondDst) {
        _mm512_storeu_si512(dst2 + i, out);
      }
    }
  } else {
    for (; i < end_64; i += 64) {
      __m512i a = _mm512_loadu_si512(local_src + i);
      __m512 lo = cvt_bf16_to_fp32(_mm512_castsi512_si256(a));
      __m512 hi = cvt_bf16_to_fp32(_mm512_extracti64x4_epi64(a, 1));
      for (int p = 0; p < num_peers; ++p) {
        __m512i b = _mm512_loadu_si512(peers[p] + i);
        lo = _mm512_add_ps(lo, cvt_bf16_to_fp32(_mm512_castsi512_si256(b)));
        hi = _mm512_add_ps(hi, cvt_bf16_to_fp32(_mm512_extracti64x4_epi64(b, 1)));
      }
      __m512i out = cvt_fp32x2_to_bf16(lo, hi);
      _mm512_storeu_si512(dst + i, out);
      if constexpr (HasSecondDst) {
        _mm512_storeu_si512(dst2 + i, out);
      }
    }
  }

  for (; i + 32 <= end_all; i += 32) {
    __m512 acc = cvt_bf16_to_fp32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(local_src + i)));
    for (int p = 0; p < num_peers; ++p) {
      acc = _mm512_add_ps(acc, cvt_bf16_to_fp32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(peers[p] + i))));
    }
    __m256i out = cvt_fp32_to_bf16(acc);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), out);
    if constexpr (HasSecondDst) {
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst2 + i), out);
    }
  }

  for (; i < end_all; i += kElemSize) {
    float val = static_cast<float>(*reinterpret_cast<const at::BFloat16*>(local_src + i));
    for (int p = 0; p < num_peers; ++p) {
      val += static_cast<float>(*reinterpret_cast<const at::BFloat16*>(peers[p] + i));
    }
    at::BFloat16 out_v = static_cast<at::BFloat16>(val);
    *reinterpret_cast<at::BFloat16*>(dst + i) = out_v;
    if constexpr (HasSecondDst) {
      *reinterpret_cast<at::BFloat16*>(dst2 + i) = out_v;
    }
  }
}

template <bool HasSecondDst = false>
static inline void reduce_fp16_range(
    char* dst,
    char* __restrict__ dst2,
    const char* local_src,
    const char* const* peers,
    int num_peers,
    size_t byte_offset,
    size_t num_elements) {
  constexpr size_t kElemSize = 2;
  size_t i = byte_offset;
  const size_t end_64 = byte_offset + (num_elements & ~size_t{31}) * kElemSize;
  const size_t end_all = byte_offset + num_elements * kElemSize;

  for (; i < end_64; i += 64) {
    __m512i a = _mm512_loadu_si512(local_src + i);
    __m512 lo = cvt_fp16_to_fp32(_mm512_castsi512_si256(a));
    __m512 hi = cvt_fp16_to_fp32(_mm512_extracti64x4_epi64(a, 1));
    for (int p = 0; p < num_peers; ++p) {
      __m512i b = _mm512_loadu_si512(peers[p] + i);
      lo = _mm512_add_ps(lo, cvt_fp16_to_fp32(_mm512_castsi512_si256(b)));
      hi = _mm512_add_ps(hi, cvt_fp16_to_fp32(_mm512_extracti64x4_epi64(b, 1)));
    }
    __m512i out = _mm512_inserti64x4(_mm512_castsi256_si512(cvt_fp32_to_fp16(lo)), cvt_fp32_to_fp16(hi), 1);
    _mm512_storeu_si512(dst + i, out);
    if constexpr (HasSecondDst) {
      _mm512_storeu_si512(dst2 + i, out);
    }
  }

  for (; i + 32 <= end_all; i += 32) {
    __m512 acc = cvt_fp16_to_fp32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(local_src + i)));
    for (int p = 0; p < num_peers; ++p) {
      acc = _mm512_add_ps(acc, cvt_fp16_to_fp32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(peers[p] + i))));
    }
    __m256i out = cvt_fp32_to_fp16(acc);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), out);
    if constexpr (HasSecondDst) {
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst2 + i), out);
    }
  }

  for (; i < end_all; i += kElemSize) {
    float val = static_cast<float>(*reinterpret_cast<const at::Half*>(local_src + i));
    for (int p = 0; p < num_peers; ++p) {
      val += static_cast<float>(*reinterpret_cast<const at::Half*>(peers[p] + i));
    }
    at::Half out_v = static_cast<at::Half>(val);
    *reinterpret_cast<at::Half*>(dst + i) = out_v;
    if constexpr (HasSecondDst) {
      *reinterpret_cast<at::Half*>(dst2 + i) = out_v;
    }
  }
}

template <bool HasSecondDst = false>
static inline void reduce_fp32_range(
    char* dst,
    char* __restrict__ dst2,
    const char* local_src,
    const char* const* peers,
    int num_peers,
    size_t byte_offset,
    size_t num_elements) {
  constexpr size_t kElemSize = 4;
  size_t i = byte_offset;
  const size_t end_64 = byte_offset + (num_elements & ~size_t{15}) * kElemSize;
  const size_t end_all = byte_offset + num_elements * kElemSize;

  for (; i < end_64; i += 64) {
    __m512 acc = _mm512_loadu_ps(reinterpret_cast<const float*>(local_src + i));
    for (int p = 0; p < num_peers; ++p) {
      acc = _mm512_add_ps(acc, _mm512_loadu_ps(reinterpret_cast<const float*>(peers[p] + i)));
    }
    _mm512_storeu_ps(reinterpret_cast<float*>(dst + i), acc);
    if constexpr (HasSecondDst) {
      _mm512_storeu_ps(reinterpret_cast<float*>(dst2 + i), acc);
    }
  }

  for (; i < end_all; i += kElemSize) {
    float val = *reinterpret_cast<const float*>(local_src + i);
    for (int p = 0; p < num_peers; ++p) {
      val += *reinterpret_cast<const float*>(peers[p] + i);
    }
    *reinterpret_cast<float*>(dst + i) = val;
    if constexpr (HasSecondDst) {
      *reinterpret_cast<float*>(dst2 + i) = val;
    }
  }
}

static inline void
reduce_bf16_buffers(int start_elements, int num_elements, char* to_buffer, char** buffers, int world_size) {
  constexpr int kElemSize = 2;
  const size_t total_bytes = static_cast<size_t>(num_elements) * kElemSize;
  const char* peers[64];
  for (int j = 1; j < world_size; ++j) {
    peers[j - 1] = buffers[j];
  }
  if (total_bytes <= 65536) {
    reduce_bf16_range(
        to_buffer,
        nullptr,
        buffers[0],
        peers,
        world_size - 1,
        static_cast<size_t>(start_elements) * kElemSize,
        num_elements);
    return;
  }
#pragma omp parallel
  {
    const int tid = omp_get_thread_num();
    const int nth = omp_get_num_threads();
    const size_t chunk = ((static_cast<size_t>(num_elements) + nth - 1) / nth + 31) & ~size_t{31};
    const size_t begin = std::min(static_cast<size_t>(tid) * chunk, static_cast<size_t>(num_elements));
    const size_t end = std::min(begin + chunk, static_cast<size_t>(num_elements));
    if (begin < end) {
      reduce_bf16_range(
          to_buffer,
          nullptr,
          buffers[0],
          peers,
          world_size - 1,
          (static_cast<size_t>(start_elements) + begin) * kElemSize,
          end - begin);
    }
  }
}

static inline void
reduce_fp16_buffers(int start_elements, int num_elements, char* to_buffer, char** buffers, int world_size) {
  constexpr int kElemSize = 2;
  const size_t total_bytes = static_cast<size_t>(num_elements) * kElemSize;
  const char* peers[64];
  for (int j = 1; j < world_size; ++j) {
    peers[j - 1] = buffers[j];
  }
  if (total_bytes <= 65536) {
    reduce_fp16_range(
        to_buffer,
        nullptr,
        buffers[0],
        peers,
        world_size - 1,
        static_cast<size_t>(start_elements) * kElemSize,
        num_elements);
    return;
  }
#pragma omp parallel
  {
    const int tid = omp_get_thread_num();
    const int nth = omp_get_num_threads();
    const size_t chunk = ((static_cast<size_t>(num_elements) + nth - 1) / nth + 31) & ~size_t{31};
    const size_t begin = std::min(static_cast<size_t>(tid) * chunk, static_cast<size_t>(num_elements));
    const size_t end = std::min(begin + chunk, static_cast<size_t>(num_elements));
    if (begin < end) {
      reduce_fp16_range(
          to_buffer,
          nullptr,
          buffers[0],
          peers,
          world_size - 1,
          (static_cast<size_t>(start_elements) + begin) * kElemSize,
          end - begin);
    }
  }
}

static inline void
reduce_fp32_buffers(int start_elements, int num_elements, char* to_buffer, char** buffers, int world_size) {
  constexpr int kElemSize = 4;
  const size_t total_bytes = static_cast<size_t>(num_elements) * kElemSize;
  const char* peers[64];
  for (int j = 1; j < world_size; ++j) {
    peers[j - 1] = buffers[j];
  }
  if (total_bytes <= 65536) {
    reduce_fp32_range(
        to_buffer,
        nullptr,
        buffers[0],
        peers,
        world_size - 1,
        static_cast<size_t>(start_elements) * kElemSize,
        num_elements);
    return;
  }
#pragma omp parallel
  {
    const int tid = omp_get_thread_num();
    const int nth = omp_get_num_threads();
    const size_t chunk = ((static_cast<size_t>(num_elements) + nth - 1) / nth + 15) & ~size_t{15};
    const size_t begin = std::min(static_cast<size_t>(tid) * chunk, static_cast<size_t>(num_elements));
    const size_t end = std::min(begin + chunk, static_cast<size_t>(num_elements));
    if (begin < end) {
      reduce_fp32_range(
          to_buffer,
          nullptr,
          buffers[0],
          peers,
          world_size - 1,
          (static_cast<size_t>(start_elements) + begin) * kElemSize,
          end - begin);
    }
  }
}

static inline void parallel_memcpy(void* to, void* from, size_t n_bytes) {
  if (n_bytes <= 65536) {
    copy_bytes_range(to, from, n_bytes);
    return;
  }
#pragma omp parallel
  {
    const int tid = omp_get_thread_num();
    const int nth = omp_get_num_threads();
    const size_t chunk = ((n_bytes + nth - 1) / nth + 63) & ~size_t{63};
    const size_t begin = std::min(static_cast<size_t>(tid) * chunk, n_bytes);
    const size_t end = std::min(begin + chunk, n_bytes);
    if (begin < end) {
      copy_bytes_range(static_cast<char*>(to) + begin, static_cast<const char*>(from) + begin, end - begin);
    }
  }
}
