#pragma once

#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/distributed/push/epilogue/common.cuh>

#include <cstdint>

namespace sglang::device::distributed::push {

/**
 * \brief MXFP8 of an epilogue's normalized rows, laid out as FlashInfer `mxfp8_quantize(is_sf_swizzled_layout=True)`
 *        does: fp8 e4m3 codes `[rows, kHiddenSize]`, and one ue8m0 scale per 32 values in 128x4 tiles, tiles of 128
 *        rows outermost, rows padded to a multiple of 128 (`scale_bytes`).
 */
template <uint32_t kHiddenSize>
struct Mxfp8Rows {
  static_assert(kHiddenSize % 128 == 0, "a scale word holds 4 groups of 32 values");
  static constexpr uint32_t kRowVecs = kHiddenSize / 8;
  static constexpr uint32_t kTileBytes = kHiddenSize / 32 * 128;  // the scales of one 128-row tile

  static constexpr int64_t scale_bytes(int64_t num_tokens) {
    return (num_tokens + 127) / 128 * kTileBytes;
  }

  /// Zeroes the scale words of the last tile's padding rows (rows >= num_tokens), spread over every thread of the
  /// grid; a word holds one row's scales of 4 groups, so these words are disjoint from the bytes `quantize` writes.
  SGL_DEVICE static void zero_padding(uint8_t* scales, uint32_t num_tokens, uint32_t row, uint32_t col) {
    const uint32_t tile_rows = num_tokens / 128 * 128;
    if (tile_rows == num_tokens) return;
    const auto words = reinterpret_cast<uint32_t*>(assume_global(scales) + tile_rows * (kHiddenSize / 32));
    for (uint32_t w = row * kRowVecs + col; w < kTileBytes / 4; w += num_tokens * kRowVecs) {
      const uint32_t swizzled = w % 128;
      if (tile_rows + swizzled / 4 + (swizzled % 4) * 32 >= num_tokens) words[w] = 0;
    }
  }

  /// fp8 e4m3 codes of the vector at `(row, col)` and, from the first of the 4 threads of a 32-value group, its
  /// ue8m0 scale.
  SGL_DEVICE static void
  quantize(const VecStorage<bf16_t>& value, fp8_e4m3_t* quantized, uint8_t* scales, uint32_t row, uint32_t col) {
    fp32x2_t v[kVecPairs<bf16_t>];
    float amax = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < kVecPairs<bf16_t>; ++j) {
      v[j] = cast<fp32x2_t>(value[j]);
      amax = fmaxf(amax, fmaxf(fabsf(v[j].x), fabsf(v[j].y)));
    }
    amax = warp::reduce_max</*kStart=*/1, /*kFinish=*/4>(amax);
    const float normalized = amax * (1.0f / 448.0f);
    const uint32_t bits = __float_as_uint(normalized);
    const uint32_t exponent = (bits >> 23) & 255;
    const uint32_t mantissa = bits & 0x7fffff;
    const bool bump = mantissa != 0 && !(exponent == 0 && mantissa <= 0x400000);
    const uint32_t sf = normalized <= 0 ? 0 : min(exponent + uint32_t(bump), 254u);
    const float inv_scale = __uint_as_float(sf == 0 ? 0 : (254 - sf) << 23);
    AlignedVector<fp8x2_e4m3_t, kVecPairs<bf16_t>> q;
#pragma unroll
    for (uint32_t j = 0; j < kVecPairs<bf16_t>; ++j) {
      q[j] = to_fp8_e4m3(fp32x2_t{v[j].x * inv_scale, v[j].y * inv_scale});
    }
    q.store(assume_global(quantized), row * kRowVecs + col);
    if (col % 4 == 0) {
      const uint32_t g = col / 4;
      const uint32_t tile = (row / 128) * (kHiddenSize / 128) + g / 4;
      scales[tile * 512 + ((row % 32) * 4 + (row / 32) % 4) * 4 + g % 4] = sf;
    }
  }
};

}  // namespace sglang::device::distributed::push
