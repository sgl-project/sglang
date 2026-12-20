#pragma once

#include <sgl_kernel/tensor.h>

#include <tvm/ffi/container/tensor.h>

#include <array>
#include <bit>
#include <cstdint>
#include <numeric>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace sglang::indexer_ef {

// Select the i-th set bit and subtract i to recover the high part.
// A row of zeros (unwritten or flushed slot) is NOT a row of padding.
inline bool decode(const uint32_t* src, int32_t* dst) {
  const auto* low = reinterpret_cast<const uint8_t*>(src);
  int i = 0;
  for (int w = 0; w < 48; ++w) {
    for (auto mask = src[128 + w]; mask; mask &= mask - 1) {
      if (i >= 512) return false;
      const int high = w * 32 + std::countr_zero(mask) - i;
      dst[i] = high == 1024 ? -1 : (high << 8) | low[i];
      ++i;
    }
  }
  return i == 512;
}

#if defined(__x86_64__)
__attribute__((target("avx512f,avx512bw,avx512vbmi2,popcnt"))) inline bool
decode_avx512(const uint32_t* src, int32_t* dst) {
  const auto* low = reinterpret_cast<const uint8_t*>(src);
  static constexpr auto ids = [] {
    std::array<uint16_t, 32> a{};
    std::iota(a.begin(), a.end(), 0);
    return a;
  }();
  const __m512i lanes = _mm512_loadu_si512(ids.data());
  alignas(64) uint16_t positions[512];
  int n = 0;
  for (int w = 0; w < 48; ++w) {
    const auto mask = src[128 + w];
    const int count = std::popcount(mask);
    if (n + count > 512) return false;
    _mm512_mask_compressstoreu_epi16(positions + n, mask, _mm512_add_epi16(lanes, _mm512_set1_epi16(w * 32)));
    n += count;
  }
  if (n != 512) return false;

  const __m512i seq = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  for (int i = 0; i < 512; i += 16) {
    const auto pos = _mm512_cvtepu16_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(positions + i)));
    const auto high = _mm512_sub_epi32(pos, _mm512_add_epi32(seq, _mm512_set1_epi32(i)));
    const auto lo = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(low + i)));
    const auto x = _mm512_or_si512(_mm512_slli_epi32(high, 8), lo);
    const auto pad = _mm512_cmpeq_epi32_mask(high, _mm512_set1_epi32(1024));
    _mm512_storeu_si512(dst + i, _mm512_mask_mov_epi32(x, pad, _mm512_set1_epi32(-1)));
  }
  return true;
}
#endif

// What decode requires of a row, for rows that are unpacked on the device,
// where a bad row cannot raise.
inline void check(tvm::ffi::TensorView packed) {
  using namespace host;
  SymbolicSize rows{"rows"};
  TensorMatcher({rows, 176}).with_dtype<int32_t>().with_device<kDLCPU>().verify(packed);
  const auto* src = static_cast<const uint32_t*>(packed.data_ptr());
  const auto count = rows.unwrap();
  for (int64_t r = 0; r < count; ++r) {
    int marks = 0;
    for (int w = 0; w < 48; ++w)
      marks += std::popcount(src[r * 176 + 128 + w]);
    RuntimeCheck(
        marks == 512, "Invalid indexer EF row ", r, ": missing capture, corrupt bitmap or position outside 256K");
  }
}

inline void unpack(tvm::ffi::TensorView packed, tvm::ffi::TensorView output) {
  using namespace host;
  SymbolicSize rows{"rows"};
  TensorMatcher({rows, 176}).with_dtype<int32_t>().with_device<kDLCPU>().verify(packed);
  TensorMatcher({rows, 512}).with_dtype<int32_t>().with_device<kDLCPU>().verify(output);
  auto decode_row = decode;
#if defined(__x86_64__)
  if (__builtin_cpu_supports("avx512vbmi2") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("popcnt"))
    decode_row = decode_avx512;
#endif
  const auto* src = static_cast<const uint32_t*>(packed.data_ptr());
  auto* dst = static_cast<int32_t*>(output.data_ptr());
  const auto count = rows.unwrap();
  for (int64_t r = 0; r < count; ++r) {
    RuntimeCheck(
        decode_row(src + r * 176, dst + r * 512),
        "Invalid indexer EF row ",
        r,
        ": missing capture, corrupt bitmap or position outside 256K");
  }
}

}  // namespace sglang::indexer_ef
