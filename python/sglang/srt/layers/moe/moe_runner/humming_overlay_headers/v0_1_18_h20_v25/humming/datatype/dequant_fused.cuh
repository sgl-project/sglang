#pragma once

#include <humming/datatype/base_conversion.cuh>
#include <humming/datatype/dtypes.cuh>
#include <humming/utils/all.cuh>


template <class TargetType>
CUDA_INLINE uint2 fused_dequant_single_for_mxfp4(const uint32_t qb, const uint32_t exp_offset) {
  static_assert(std::is_same<TargetType, Float8E4M3>::value || std::is_same<TargetType, Int8>::value);
  return {0, 0};
}


template <bool kUseDp2a = false>
CUDA_INLINE uint2 fused_dequant_single_fp8_impl(const uint32_t qb, const uint32_t exp_offset) {
  uint32_t exp_offset_buffer1 = (exp_offset * 0x08080800) + ((0x03020100 << 2) - 0x00000400);
  uint32_t exp_offset_buffer2 = (exp_offset * 0x08080808) + (0x07060504 << 2);

  uint32_t qb_selectors = qb & 0x77777777;
  uint32_t qb_selectors_hi;
  if constexpr (kUseDp2a) {
    uint32_t sel256;
    asm("mov.u32 %0, 0x100;" : "=r"(sel256));
    asm("dp2a.lo.u32.u32 %0, %1, %2, 0;" : "=r"(qb_selectors_hi) : "r"(qb_selectors), "r"(sel256));
  } else {
    qb_selectors_hi = qb_selectors >> 16;
  }
  uint32_t exp_offsets[2] = {
      prmt(exp_offset_buffer1, exp_offset_buffer2, qb_selectors),
      prmt(exp_offset_buffer1, exp_offset_buffer2, qb_selectors_hi)};

  uint32_t res[2] = {
      lop3_and_or(qb << 4, 0x80808080, exp_offsets[0]),
      lop3_and_or(qb, 0x80808080, exp_offsets[1])};

  return *reinterpret_cast<uint2 *>(res);
}

template <>
CUDA_INLINE uint2 fused_dequant_single_for_mxfp4<Float8E4M3>(const uint32_t qb, const uint32_t exp_offset) {
  return fused_dequant_single_fp8_impl<false>(qb, exp_offset);
}


template <>
CUDA_INLINE uint2 fused_dequant_single_for_mxfp4<Int8>(const uint32_t qb, const uint32_t exp_offset) {
  uint32_t buffer1 = 0x03020100 << exp_offset;
  uint32_t buffer2 = 0x0C080604 << exp_offset;

  uint32_t res[2];
  uint32_t signs[2] = {qb >> 3, qb >> 7};
  uint32_t qb_selectors = qb & 0x77777777;
  uint32_t int8s[2] = {
      prmt(buffer1, buffer2, qb_selectors),
      prmt(buffer1, buffer2, qb_selectors >> 16)};

  PRAGMA_UNROLL
  for (uint32_t i = 0; i < 2; i++) {
    uint32_t val = prmt(int8s[0], int8s[1], 0x6420 + 0x1111 * i);
    uint32_t flag = signs[i] & 0x01010101;
    uint32_t mask = flag * 0xFF;
    res[i] = (val - flag) ^ mask;
  }

  return *reinterpret_cast<uint2 *>(res);
}

template <class TargetType, uint32_t kCount, bool kUseWgmma>
CUDA_INLINE void fused_dequant_for_mxfp4(const uint32_t *qb_ptrs, uint32_t *res_ptrs, uint32_t *scales_ptr) {
  PRAGMA_UNROLL
  for (uint32_t i = 0; i < kCount * 2; i++) {
    uint32_t scale_word = scales_ptr[i / 4];
    uint32_t byte_selector = 1u << (8 * (i % 4));
    uint32_t exp_offset = __dp4a(scale_word, byte_selector, 0u);
    uint2 res;
    if constexpr (std::is_same<TargetType, Float8E4M3>::value && kCount == 1) {
      res = fused_dequant_single_fp8_impl<true>(qb_ptrs[i], exp_offset);
    } else {
      res = fused_dequant_single_for_mxfp4<TargetType>(qb_ptrs[i], exp_offset);
    }
    res_ptrs[i * 2] = res.x;
    res_ptrs[i * 2 + 1] = res.y;
  }

  if constexpr (kUseWgmma) {
    PRAGMA_UNROLL
    for (uint32_t i = 0; i < kCount; i++) {
      uint32_t tmp = res_ptrs[i * 4 + 1];
      res_ptrs[i * 4 + 1] = res_ptrs[i * 4 + 2];
      res_ptrs[i * 4 + 2] = tmp;
    }
  }
}
