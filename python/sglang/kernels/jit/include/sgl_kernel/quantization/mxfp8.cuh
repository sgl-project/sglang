#pragma once

#include <sgl_kernel/utils.cuh>

#include <cstdint>

namespace sglang::device::mxfp8 {

// Compute the UE8M0 block scale and its FP32 reciprocal for a 32-element MXFP8 group.
SGL_DEVICE uint8_t ue8m0_scale_from_amax(float amax, float& inv_scale) {
  const float normalized = amax * (1.0f / 448.0f);
  const uint32_t bits = __float_as_uint(normalized);
  const uint32_t exponent = (bits >> 23) & 0xFFu;
  const uint32_t mantissa = bits & 0x7FFFFFu;
  // Match flashinfer / mxfp8_quantize_swizzled: a NaN group uses scale 255
  // with a zero multiplier.
  if (exponent == 0xFFu && mantissa != 0u) {
    inv_scale = 0.0f;
    return 255u;
  }
  const bool bump = (mantissa != 0u) && !((exponent == 0u) && (mantissa <= 0x400000u));
  const uint32_t sf = (normalized <= 0.0f) ? 0u : min(exponent + static_cast<uint32_t>(bump), 254u);
  inv_scale = (sf == 0u) ? 0.0f : __uint_as_float((254u - sf) << 23);
  return static_cast<uint8_t>(sf);
}

// Byte offset of (row, group) in FlashInfer's 128x4 swizzled MXFP8 scale layout.
SGL_DEVICE uint64_t swizzle_128x4_offset(uint64_t row, uint64_t group, uint64_t n_col_blocks) {
  const uint64_t tile = (row >> 7) * n_col_blocks + (group >> 2);
  return (tile << 9) + ((row & 31ull) << 4) + (((row & 127ull) >> 5) << 2) + (group & 3ull);
}

}  // namespace sglang::device::mxfp8
