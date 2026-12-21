// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#ifndef CPU_MICRO_GEMM_IMPL_HPP
#define CPU_MICRO_GEMM_IMPL_HPP

#include <ATen/cpu/vec/functional.h>
#include <c10/macros/Macros.h>
#include <c10/util/Exception.h>

#include <cstdint>
#include <type_traits>

namespace cpu_micro_gemm {
#define DEFINE_CPU_MICRO_GEMM_PARAMS                                        \
  scalar_t *__restrict__ a_ptr, scalar_t *__restrict__ b_ptr,               \
      float *__restrict__ c_ptr, const int32_t m, const int32_t k,          \
      const int64_t lda, const int64_t b_n_group_stride, const int64_t ldc, \
      const bool accum_c

#define CPU_MICRO_GEMM_PARAMS \
  a_ptr, b_ptr, c_ptr, m, k, lda, b_n_group_stride, ldc, accum_c

// Note: weights for MicroGemm should be packed as (output_size / 16) contiguous
// blocks, means the logical shape of blocks is [16, input_size]. And the actual
// layout of blocks can be ISA-specific.
template <typename scalar_t>
class MicroGemm {
 public:
  static constexpr int32_t MaxMSize = 16;
  static constexpr int32_t NSize = 16;
  static constexpr int32_t WeightOCGroupSize = 16;
  // callers must pack A matrix before GEMM
  static constexpr bool PackA = false;

 public:
  void gemm(DEFINE_CPU_MICRO_GEMM_PARAMS) {
    TORCH_CHECK(false, "Unimplemented MicroGemm.");
  }
};

template <int32_t n_size, typename scalar_t>
C10_ALWAYS_INLINE void add_bias_epilogue(
    const float* c_ptr, float* d_ptr, const scalar_t* __restrict__ bias_ptr, int32_t m, int64_t ldc, int64_t ldd) {
  using FloatVec = at::vec::Vectorized<float>;
  constexpr int lanes = FloatVec::size();
  static_assert(n_size % 16 == 0 && n_size <= 256);
  static_assert(n_size % (2 * lanes) == 0);

  FloatVec bias_vecs[n_size / lanes];
  for (int col = 0; col < n_size; col += 2 * lanes) {
    const int v = col / lanes;
    if constexpr (std::is_same_v<scalar_t, float>) {
      bias_vecs[v] = FloatVec::loadu(bias_ptr + col);
      bias_vecs[v + 1] = FloatVec::loadu(bias_ptr + col + lanes);
    } else {
      at::vec::load_to_float(bias_ptr + col, bias_vecs[v], bias_vecs[v + 1]);
    }
  }

  for (int32_t row = 0; row < m; ++row) {
    for (int col = 0; col < n_size; col += lanes) {
      const FloatVec values = FloatVec::loadu(c_ptr + col);
      (values + bias_vecs[col / lanes]).store(d_ptr + col);
    }
    c_ptr += ldc;
    d_ptr += ldd;
  }
}

}  // namespace cpu_micro_gemm

#endif
