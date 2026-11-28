/*
 * Copyright (c) 2026 by FlashInfer team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
// FlashInfer's AIR top-p renorm (air_top_p.cuh, AirTopPRenormProb) with its apply step split
// over CTAs. Init and Radix are FlashInfer's kernels on FlashInfer's workspace layout; the
// apply step keeps AirTopPRenormApplyKernel's per-thread partial sums and its 1024-thread
// cub::BlockReduce, so every output bit matches. The module is built with --use_fast_math, as
// FlashInfer builds its sampling module, so comparisons and arithmetic flush the same way.
#pragma once

#include <sgl_kernel/ffi.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <sgl_kernel/ptx/async.cuh>

#include <cub/cub.cuh>
#include <dlpack/dlpack.h>
#include <flashinfer/air_top_p.cuh>
#include <tvm/ffi/container/tensor.h>

#include "air_top_p_radix_native.cuh"
#include <array>
#include <cstddef>
#include <cstdint>

namespace sglang {

namespace top_p_multi_cta {

namespace air = flashinfer::sampling::air_top_p;

// AirTopPRenormApplyKernel's block size: thread t sums elements t, t + 1024, ... of its row.
constexpr uint32_t kApplyThreads = 1024;
// Vectors per thread the write kernel loads before its norm reduction, to overlap the two.
constexpr uint32_t kWritePrefetch = 4;

SGL_DEVICE void cp_async_wait_all() {
  asm volatile("cp.async.wait_all;" ::: "memory");
}

template <uint32_t kVec>
SGL_DEVICE void cp_async_floats(float* dst, const float* src) {
  const uint32_t dst_smem = device::ptx::to_shared(dst);
  if constexpr (kVec == 4) {
    device::ptx::cp_async_16B(dst_smem, src);
  } else if constexpr (kVec == 2) {
    device::ptx::cp_async_ca_8B(dst_smem, src);
  } else {
    device::ptx::cp_async_ca_4B(dst_smem, src);
  }
}

// The row's top-p threshold, exactly as AirTopPRenormApplyKernel derives it.
SGL_DEVICE float row_threshold(const air::Counter<float>* counters, uint32_t row) {
  return air::twiddleOut<float>(counters[row].kthValueBits, false);
}

// CTA s of a row runs virtual threads [s * kThreads, (s + 1) * kThreads) of the apply kernel's
// 1024, each summing its elements in the original order. Its column slice of every 1024-wide
// stripe is staged in shared memory first, so the whole slice is in flight at once.
template <uint32_t kVec, uint32_t kSumCtas>
__global__ void __launch_bounds__(kApplyThreads / kSumCtas) apply_partial_sum_kernel(
    const float* __restrict__ probs,
    const air::Counter<float>* __restrict__ counters,
    float* __restrict__ partials,
    uint32_t d) {
  constexpr uint32_t kThreads = kApplyThreads / kSumCtas;
  constexpr uint32_t kVecsPerStripe = kThreads / kVec;
  static_assert(kApplyThreads % kSumCtas == 0 && kThreads % kVec == 0);
  // [ceil(d / 1024), kThreads]; [stripe, c] holds row element stripe * 1024 + first_col + c.
  extern __shared__ __align__(16) float stripes[];

  const uint32_t row = blockIdx.y;
  const uint32_t first_col = blockIdx.x * kThreads;
  const float* row_probs = probs + static_cast<size_t>(row) * d;
  const float threshold = row_threshold(counters, row);
  const uint32_t num_vecs = (d + kApplyThreads - 1) / kApplyThreads * kVecsPerStripe;
  for (uint32_t v = threadIdx.x; v < num_vecs; v += kThreads) {
    const uint32_t stripe = v / kVecsPerStripe;
    const uint32_t col = v % kVecsPerStripe * kVec;
    const uint32_t i = stripe * kApplyThreads + first_col + col;
    // d % kVec == 0, so a vector is either wholly inside the row or wholly past it.
    if (i < d) cp_async_floats<kVec>(stripes + stripe * kThreads + col, row_probs + i);
  }
  cp_async_wait_all();
  __syncthreads();

  float thread_sum = 0.0f;
  uint32_t stripe = 0;
  for (uint32_t i = first_col + threadIdx.x; i < d; i += kApplyThreads, ++stripe) {
    const float val = stripes[stripe * kThreads + threadIdx.x];
    if (val >= threshold) thread_sum += val;
  }
  partials[row * kApplyThreads + first_col + threadIdx.x] = thread_sum;
}

template <std::size_t kVec>
SGL_DEVICE void renorm_vec(device::AlignedVector<float, kVec>& v, float threshold, float norm) {
#pragma unroll
  for (std::size_t j = 0; j < kVec; ++j) {
    v[j] = (v[j] >= threshold) ? v[j] * norm : 0.0f;
  }
}

// Each CTA re-reduces the row's 1024 partials with the apply kernel's BlockReduce (same
// thread order, same total and norm), then renormalizes its `slice_len` elements of the row.
template <uint32_t kVec>
__global__ void __launch_bounds__(kApplyThreads) apply_write_kernel(
    const float* __restrict__ probs,
    float* __restrict__ renorm_probs,
    const air::Counter<float>* __restrict__ counters,
    const float* __restrict__ partials,
    uint32_t d,
    uint32_t slice_len) {
  using Vec = device::AlignedVector<float, kVec>;
  using BlockReduce = cub::BlockReduce<float, kApplyThreads>;
  constexpr uint32_t kStride = kApplyThreads * kVec;
  __shared__ typename BlockReduce::TempStorage reduce_storage;
  __shared__ float shared_norm;

  const uint32_t row = blockIdx.y;
  const float* src = probs + static_cast<size_t>(row) * d;
  float* dst = renorm_probs + static_cast<size_t>(row) * d;
  const uint32_t begin = blockIdx.x * slice_len + threadIdx.x * kVec;
  const uint32_t end = min(d, (blockIdx.x + 1) * slice_len);

  Vec head[kWritePrefetch];
#pragma unroll
  for (uint32_t k = 0; k < kWritePrefetch; ++k) {
    if (begin + k * kStride < end) head[k].load(src + begin + k * kStride);
  }
  const float threshold = row_threshold(counters, row);
  const float total_sum = BlockReduce(reduce_storage).Sum(partials[row * kApplyThreads + threadIdx.x]);
  if (threadIdx.x == 0) shared_norm = (total_sum > 1e-8f) ? (1.0f / total_sum) : 1.0f;
  __syncthreads();
  const float norm = shared_norm;

#pragma unroll
  for (uint32_t k = 0; k < kWritePrefetch; ++k) {
    if (begin + k * kStride < end) {
      renorm_vec(head[k], threshold, norm);
      head[k].store(dst + begin + k * kStride);
    }
  }
  for (uint32_t i = begin + kWritePrefetch * kStride; i < end; i += kStride) {
    Vec v;
    v.load(src + i);
    renorm_vec(v, threshold, norm);
    v.store(dst + i);
  }
}

// AirTopPRenormProb's workspace, followed by the apply step's [rows, 1024] partial sums.
template <bool kDeterministic>
struct Workspace {
  using HisT = air::HisT<kDeterministic, float>;

  air::Counter<float>* counters;
  HisT* histograms;
  air::IdxT* count_histograms;
  float* buf1;
  float* buf2;
  float* partials;

  static auto align256(size_t bytes) -> size_t {
    return (bytes + 255) / 256 * 256;
  }

  // The byte offsets of AirTopPRenormProb, then the partials; the last entry is the total.
  static auto offsets(uint32_t rows, uint32_t d) -> std::array<size_t, 7> {
    const size_t buf_len = air::calcBufLen<float>(static_cast<air::IdxT>(d));
    std::array<size_t, 7> at{};
    at[1] = at[0] + align256(sizeof(air::Counter<float>) * rows);
    at[2] = at[1] + align256(sizeof(HisT) * air::NUM_BUCKETS * rows);
    at[3] = at[2] + align256(sizeof(air::IdxT) * air::NUM_BUCKETS * rows);
    at[4] = at[3] + align256(sizeof(float) * buf_len * rows);
    at[5] = at[4] + align256(sizeof(float) * buf_len * rows);
    at[6] = at[5] + sizeof(float) * kApplyThreads * rows;
    return at;
  }

  static auto carve(void* base, uint32_t rows, uint32_t d) -> Workspace {
    const auto at = offsets(rows, d);
    auto* bytes = static_cast<uint8_t*>(base);
    return {
        reinterpret_cast<air::Counter<float>*>(bytes + at[0]),
        reinterpret_cast<HisT*>(bytes + at[1]),
        reinterpret_cast<air::IdxT*>(bytes + at[2]),
        reinterpret_cast<float*>(bytes + at[3]),
        reinterpret_cast<float*>(bytes + at[4]),
        reinterpret_cast<float*>(bytes + at[5]),
    };
  }
};

// AirTopPRenormProb's Init kernel and radix passes, launched as it launches them. kNativeAtomicRadix
// runs the radix passes with native 32-bit shared-memory histogram atomics (deterministic only).
template <bool kDeterministic, bool kNativeAtomicRadix>
void launch_threshold_search(
    const Workspace<kDeterministic>& ws, const float* probs, float* top_p, uint32_t rows, uint32_t d, DLDevice device) {
  using namespace host;
  using HisT = typename Workspace<kDeterministic>::HisT;
  constexpr auto init_kernel = air::AirTopPRenormInitKernel<float, HisT>;
  static_assert(!kNativeAtomicRadix || kDeterministic, "native atomics need integer histograms");
  constexpr auto radix_kernel = [] {
    if constexpr (kNativeAtomicRadix) {
      return air_native::RadixKernelNativeAtomics;
    } else {
      return air::AirTopPRenormRadixKernel<kDeterministic, float>;
    }
  }();

  // top_p_val is unused when top_p_arr is set.
  LaunchKernel(rows, 256, device)(
      init_kernel, ws.counters, static_cast<int>(d), probs, top_p, 0.0f, ws.histograms, ws.count_histograms);
  const uint32_t radix_ctas = air::CalcAirTopPBlockNum<kDeterministic, float>(
      static_cast<int>(rows), static_cast<int>(d), static_cast<int>(runtime::get_sm_count(device.device_id)));
  for (int pass = 0; pass < air::NUM_PASSES<float>; ++pass) {
    LaunchKernel(dim3(radix_ctas, rows), air::BLOCK_SIZE, device)(
        radix_kernel, ws.counters, ws.histograms, ws.count_histograms, pass, ws.buf1, ws.buf2);
  }
}

template <uint32_t kVec, uint32_t kSumCtas, uint32_t kWriteCtas, bool kDeterministic>
void launch_split_apply(
    const Workspace<kDeterministic>& ws,
    const float* probs,
    float* renorm_probs,
    uint32_t rows,
    uint32_t d,
    DLDevice device) {
  using namespace host;
  constexpr auto partial_kernel = apply_partial_sum_kernel<kVec, kSumCtas>;
  constexpr auto write_kernel = apply_write_kernel<kVec>;

  const size_t stripe_bytes = div_ceil(d, kApplyThreads) * (kApplyThreads / kSumCtas) * sizeof(float);
  const size_t max_smem = runtime::get_max_smem_per_block(device.device_id);
  CHECK_HOST(stripe_bytes <= max_smem) << "multi-CTA top-p: a vocabulary of " << d << " needs " << stripe_bytes
                                       << " B of shared memory per CTA, the device allows " << max_smem;
  // No static shared memory in this kernel, so the whole opt-in limit is valid as its dynamic limit.
  runtime::set_max_dynamic_smem_per_device<partial_kernel>(device.device_id, max_smem);
  LaunchKernel(dim3(kSumCtas, rows), kApplyThreads / kSumCtas, device, stripe_bytes)(
      partial_kernel, probs, ws.counters, ws.partials, d);

  const uint32_t slice_len = div_ceil(div_ceil(d, kWriteCtas), kVec) * kVec;
  LaunchKernel(dim3(div_ceil(d, slice_len), rows), kApplyThreads, device)(
      write_kernel, probs, renorm_probs, ws.counters, ws.partials, d, slice_len);
}

}  // namespace top_p_multi_cta

/**
 * \brief FlashInfer `top_p_renorm_probs(probs, top_p, is_deterministic=kDeterministic)` on a
 *        vocabulary of at least 2048 (the AIR path), bit for bit, with the apply step on
 *        kSumCtas + kWriteCtas CTAs per row instead of one.
 *
 * \tparam kVec           Load width in floats; must divide the vocabulary size.
 * \tparam kDeterministic FlashInfer's is_deterministic (integer histograms).
 * \tparam kSumCtas       CTAs per row of the partial-sum kernel; divides 1024.
 * \tparam kWriteCtas     CTAs per row of the write kernel.
 * \tparam kNativeAtomicRadix Radix passes keep the shared-memory mantissa sums in two uint32 words
 *                       with native atomics (needs kDeterministic); same integer histograms, so the
 *                       same bits.
 * \param probs           [rows, vocab] fp32, contiguous.
 * \param renorm_probs    [rows, vocab] fp32 output.
 * \param top_p           [rows] fp32 thresholds.
 */
template <uint32_t kVec, bool kDeterministic, uint32_t kSumCtas, uint32_t kWriteCtas, bool kNativeAtomicRadix>
void air_top_p_renorm_multi_cta(
    tvm::ffi::TensorView probs, tvm::ffi::TensorView renorm_probs, tvm::ffi::TensorView top_p) {
  using namespace host;
  using namespace top_p_multi_cta;
  static_assert(kVec == 1 || kVec == 2 || kVec == 4);

  auto rows_sym = SymbolicSize{"rows"};
  auto vocab_sym = SymbolicSize{"vocab_size"};
  auto device_sym = SymbolicDevice{};
  TensorMatcher({rows_sym, vocab_sym})  //
      .with_dtype<float>()
      .with_device<kDLCUDA>(device_sym)
      .ensure_alignment(kVec * sizeof(float))
      .verify(probs)
      .verify(renorm_probs);
  TensorMatcher({rows_sym})  //
      .with_dtype<float>()
      .with_device(device_sym)
      .verify(top_p);
  const auto rows = static_cast<uint32_t>(rows_sym.unwrap());
  const auto d = static_cast<uint32_t>(vocab_sym.unwrap());
  const DLDevice device = device_sym.unwrap();
  CHECK_HOST(d >= static_cast<uint32_t>(air::NUM_BUCKETS))
      << "AIR top-p runs on a vocabulary of at least " << air::NUM_BUCKETS << ", got " << d;
  CHECK_HOST(d % kVec == 0) << "vocabulary " << d << " is not a multiple of the load width " << kVec;
  if (rows == 0) return;

  const auto bytes = Workspace<kDeterministic>::offsets(rows, d).back();
  auto workspace = host::ffi::alloc_workspace_tensor(bytes, device);
  const auto ws = Workspace<kDeterministic>::carve(workspace.data_ptr(), rows, d);
  const auto* probs_ptr = static_cast<const float*>(probs.data_ptr());
  launch_threshold_search<kDeterministic, kNativeAtomicRadix>(
      ws, probs_ptr, static_cast<float*>(top_p.data_ptr()), rows, d, device);
  launch_split_apply<kVec, kSumCtas, kWriteCtas>(
      ws, probs_ptr, static_cast<float*>(renorm_probs.data_ptr()), rows, d, device);
}

}  // namespace sglang
