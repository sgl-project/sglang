// SPDX-License-Identifier: Apache-2.0
// This rank's routed expert rows, equal to the Triton _routed_rows in inkling2_moe.py:
// rows in [offsets[0], offsets[E]) of x, scaled like the NVFP4 GEMM output when
// scales are given, rounded to bfloat16; written into a routed exchange slot,
// or into a dense output whose other rows are zero.

#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <cstdint>
#include <cuda_bf16.h>

namespace sglang::inkling2_routed_rows {

constexpr int kMaxExperts = 256;

template <typename T>
struct In;
template <>
struct In<float> {
  static constexpr int kVec = 8;
  struct Raw {
    float4 a, b;
  };
  __device__ __forceinline__ static float get(Raw const& r, int i) {
    return i < 4 ? (&r.a.x)[i] : (&r.b.x)[i - 4];
  }
};
template <>
struct In<__nv_bfloat16> {
  static constexpr int kVec = 8;
  using Raw = uint4;
  __device__ __forceinline__ static float get(Raw const& r, int i) {
    return __bfloat162float(reinterpret_cast<__nv_bfloat16 const*>(&r)[i]);
  }
};

// OWNED: write only rows in [offsets[0], offsets[E]) into out + slot (the
// exchange's current slot); otherwise write every row, zero outside. Each row
// is split over kChunks CTAs.
constexpr int kChunks = 4;

template <int H, typename T, bool SCALED, bool OWNED>
__global__ void __launch_bounds__(H / In<T>::kVec / kChunks) routed_rows_kernel(
    T const* __restrict__ x,
    float const* __restrict__ x_amax,
    float const* __restrict__ w_amax,
    float const* __restrict__ w_denominator,
    int const* __restrict__ offsets,
    int experts,
    __nv_bfloat16* out,
    int64_t const* calls,
    int64_t slot_size,
    int rows) {
  constexpr int kVec = In<T>::kVec;
  using Raw = typename In<T>::Raw;
  __shared__ int bounds[kMaxExperts + 1];
  // Offsets, amax, and the weight scales come from kernels before the
  // preceding GEMM: read them while it finishes.
  for (int e = threadIdx.x; e <= experts; e += blockDim.x)
    bounds[e] = offsets[e];
  float rcp = 0.0f;
  if constexpr (SCALED) rcp = __frcp_rn(__fmul_rn(1536.0f, *w_denominator));
  __syncthreads();
  int const lo = bounds[0], hi = bounds[experts];
  int const col = ((blockIdx.x % kChunks) * blockDim.x + threadIdx.x) * kVec;
  int const first = (OWNED ? lo : 0) + blockIdx.x / kChunks;
  int const last = OWNED ? hi : rows;
  int const stride = gridDim.x / kChunks;
  auto scale_of = [&](int row) {
    int e = 0;
    for (int step = kMaxExperts; step > 0; step /= 2)
      if (e + step < experts && bounds[e + step] <= row) e += step;
    return __fmul_rn(__fmul_rn(x_amax[row], w_amax[e]), rcp);
  };
  float scale = 0.0f;
  if (SCALED && first < last && first >= lo && first < hi) scale = scale_of(first);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (OWNED && calls != nullptr) out += (calls[0] & 1) * slot_size;
  for (int row = first; row < last; row += stride) {
    alignas(16) __nv_bfloat16 values[kVec];
    if (row >= lo && row < hi) {
      Raw raw = *reinterpret_cast<Raw const*>(x + int64_t(row) * H + col);
      if constexpr (SCALED) {
        if (row != first) scale = scale_of(row);
#pragma unroll
        for (int i = 0; i < kVec; ++i)
          values[i] = __float2bfloat16_rn(__fmul_rn(In<T>::get(raw, i), scale));
      } else {
#pragma unroll
        for (int i = 0; i < kVec; ++i)
          values[i] = __float2bfloat16_rn(In<T>::get(raw, i));
      }
    } else {
#pragma unroll
      for (int i = 0; i < kVec; ++i)
        values[i] = __float2bfloat16_rn(0.0f);
    }
    *reinterpret_cast<uint4*>(out + int64_t(row) * H + col) = *reinterpret_cast<uint4*>(values);
  }
  asm volatile("griddepcontrol.launch_dependents;");
}

template <int H, typename T, bool SCALED, bool OWNED>
void run(
    tvm::ffi::TensorView x,
    tvm::ffi::Optional<tvm::ffi::TensorView> x_amax,
    tvm::ffi::Optional<tvm::ffi::TensorView> w_amax,
    tvm::ffi::Optional<tvm::ffi::TensorView> w_denominator,
    tvm::ffi::TensorView offsets,
    tvm::ffi::TensorView out,
    tvm::ffi::Optional<tvm::ffi::TensorView> calls,
    int64_t slot_size,
    int32_t blocks) {
  static_assert(H % (In<T>::kVec * kChunks) == 0 && H / In<T>::kVec / kChunks <= 1024);

  auto rows = host::SymbolicSize{"rows"};
  auto device = host::SymbolicDevice{};
  device.set_options<kDLGPU>();

  host::TensorMatcher({-1})  //
      .with_dtype<int32_t>()
      .with_device(device)
      .verify(offsets);
  const auto experts = offsets.size(0) - 1;
  CHECK_HOST(experts > 0 && experts <= kMaxExperts) << experts;

  host::TensorMatcher({rows, H})  //
      .with_dtype<T>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(x);
  const auto num_rows = rows.unwrap();

  float const* x_amax_ptr = nullptr;
  float const* w_amax_ptr = nullptr;
  float const* w_denom_ptr = nullptr;
  if constexpr (SCALED) {
    CHECK_HOST(x_amax.has_value() && w_amax.has_value() && w_denominator.has_value());
    host::TensorMatcher({rows})  //
        .with_dtype<fp32_t>()
        .with_device(device)
        .verify(x_amax.value());
    host::TensorMatcher({experts})  //
        .with_dtype<fp32_t>()
        .with_device(device)
        .verify(w_amax.value());
    host::TensorMatcher({1})  //
        .with_dtype<fp32_t>()
        .with_device(device)
        .verify(w_denominator.value());
    x_amax_ptr = static_cast<float const*>(x_amax.value().data_ptr());
    w_amax_ptr = static_cast<float const*>(w_amax.value().data_ptr());
    w_denom_ptr = static_cast<float const*>(w_denominator.value().data_ptr());
  } else {
    CHECK_HOST(!x_amax.has_value() && !w_amax.has_value() && !w_denominator.has_value());
  }

  int64_t const* calls_ptr = nullptr;
  const auto min_elems = num_rows * H;
  if constexpr (OWNED) {
    CHECK_HOST(calls.has_value());
    host::TensorMatcher({-1})  //
        .with_dtype<int64_t>()
        .with_device(device)
        .verify(calls.value());
    CHECK_HOST(calls.value().size(0) >= 1) << calls.value().size(0);
    CHECK_HOST(slot_size >= min_elems && slot_size % In<T>::kVec == 0) << slot_size << ' ' << min_elems;
    host::TensorMatcher({-1})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(out);
    CHECK_HOST(out.size(0) >= slot_size + min_elems) << out.size(0) << ' ' << (slot_size + min_elems);
    calls_ptr = static_cast<int64_t const*>(calls.value().data_ptr());
  } else {
    CHECK_HOST(!calls.has_value());
    host::TensorMatcher({rows, H})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(out);
  }

  CHECK_HOST(blocks > 0) << blocks;

  host::LaunchKernel(static_cast<uint32_t>(blocks) * kChunks, H / In<T>::kVec / kChunks, device.unwrap())
      .enable_pdl(true)(
          routed_rows_kernel<H, T, SCALED, OWNED>,
          static_cast<T const*>(x.data_ptr()),
          x_amax_ptr,
          w_amax_ptr,
          w_denom_ptr,
          static_cast<int const*>(offsets.data_ptr()),
          static_cast<int>(experts),
          static_cast<bf16_t*>(out.data_ptr()),
          calls_ptr,
          slot_size,
          static_cast<int>(num_rows));
}

}  // namespace sglang::inkling2_routed_rows
