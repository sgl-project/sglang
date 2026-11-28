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
// Modified for SGLang: FlashInfer's AIR top-p radix pass (AirTopPRenormRadixKernel, deterministic fp32
// histograms) with the shared-memory mantissa sums kept as two uint32 words instead of one uint64. A
// 64-bit shared-memory atomicAdd compiles to a compare-and-swap spin loop (ATOMS.CAST.SPIN.64), which
// serializes the lanes of a warp that hit the same bucket; a 32-bit add is one native instruction. The
// low word takes every add; the add that wraps it bumps the high word. The flush rebuilds the same
// uint64 sums for FlashInfer's global histograms, so the threshold, the kept set and every output bit
// stay those of FlashInfer's kernel.
#pragma once

#include <flashinfer/air_top_p.cuh>

#include <cstdint>

namespace sglang {
namespace top_p_multi_cta {
namespace air_native {

using namespace flashinfer::sampling::air_top_p;

// Adds `value`'s 23-bit mantissa to bucket `bucket` of the two-word sums. Atomic adds to one word are
// serialized, so exactly the add whose old + mantissa passes 2^32 sees the wrap and carries it.
__device__ __forceinline__ void histAddNative(uint32_t* histogramSmem, int bucket, float value) {
  uint32_t const mantissa = calcMantissa(value);
  uint32_t const old = atomicAdd(histogramSmem + bucket, mantissa);
  if (old + mantissa < old) atomicAdd(histogramSmem + NUM_BUCKETS + bucket, 1u);
}

// histogramSmem: [2, NUM_BUCKETS] uint32, row 0 the low words of the mantissa sums, row 1 the high words.
__device__ __forceinline__ void filterAndHistogramNativeAtomics(
    float const* inBuf,
    float* outBuf,
    int previousLen,
    Counter<float>* counter,
    HisT<true, float>* histogram,
    IdxT* countHistogram,
    uint32_t* histogramSmem,
    IdxT* countHistogramSmem,
    int pass) {
  using T = float;
  for (IdxT i = threadIdx.x; i < NUM_BUCKETS; i += blockDim.x) {
    histogramSmem[i] = 0;
    histogramSmem[NUM_BUCKETS + i] = 0;
    countHistogramSmem[i] = 0;
  }
  __syncthreads();
  int const startBit = calcStartBit<T>(pass);
  uint32_t const mask = calcMask<T>(pass);
  if (pass == 0) {
    auto f = [startBit, mask, histogramSmem, countHistogramSmem](T value, IdxT) {
      int bucket = calcBucket<T>(value, startBit, mask);
      histAddNative(histogramSmem, bucket, value);
      atomicAdd(countHistogramSmem + bucket, static_cast<IdxT>(1));
    };
    vectorizedProcess<T>(
        static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x,
        static_cast<size_t>(blockDim.x) * gridDim.x,
        inBuf,
        previousLen,
        f);
  } else {
    IdxT* pFilterCnt = &counter->filterCnt;
    auto const kthValueBits = counter->kthValueBits;
    int const previousStartBit = calcStartBit<T>(pass - 1);
    auto f = [outBuf, startBit, mask, previousStartBit, kthValueBits, pFilterCnt, histogramSmem, countHistogramSmem](
                 T value, IdxT) {
      auto const previousBits = (twiddleIn(value, false) >> previousStartBit) << previousStartBit;
      if (previousBits == kthValueBits) {
        if (outBuf) {
          IdxT pos = atomicAdd(pFilterCnt, static_cast<IdxT>(1));
          outBuf[pos] = value;
        }
        int bucket = calcBucket<T>(value, startBit, mask);
        histAddNative(histogramSmem, bucket, value);
        atomicAdd(countHistogramSmem + bucket, static_cast<IdxT>(1));
      }
    };
    vectorizedProcess<T>(
        static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x,
        static_cast<size_t>(blockDim.x) * gridDim.x,
        inBuf,
        previousLen,
        f);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < NUM_BUCKETS; i += blockDim.x) {
    uint64_t const mantissaSum = (static_cast<uint64_t>(histogramSmem[NUM_BUCKETS + i]) << 32) | histogramSmem[i];
    if (mantissaSum != 0)
      atomicAdd(reinterpret_cast<unsigned long long*>(histogram + i), static_cast<unsigned long long>(mantissaSum));
    if (countHistogramSmem[i] != 0) atomicAdd(countHistogram + i, countHistogramSmem[i]);
  }
}

__global__ void RadixKernelNativeAtomics(
    Counter<float>* counters,
    HisT<true, float>* histograms,
    IdxT* countHistograms,
    int const pass,
    float* buf1,
    float* buf2) {
  using T = float;
  constexpr bool IsDeterministic = true;
  int const batchId = blockIdx.y;
  auto counter = counters + batchId;
  AccT currentSum;
  IdxT previousLen, currentLen;
  if (pass == 0) {
    currentSum = 0;
    previousLen = counter->len;
    currentLen = counter->len;
  } else {
    currentSum = counter->sum;
    currentLen = counter->len;
    previousLen = counter->previousLen;
  }
  if (currentLen == 0) return;
  IdxT const bufLen = calcBufLen<T>(counter->oriLen);
  T const* inBuf = nullptr;
  T* outBuf = nullptr;
  setBufPointers(counter->in, buf1 + bufLen * batchId, buf2 + bufLen * batchId, pass, inBuf, outBuf);
  if (pass == 0 || pass == 1 || previousLen > bufLen) {
    inBuf = counter->in;
    previousLen = counter->oriLen;
  }
  if (pass == 0 || currentLen > bufLen) {
    outBuf = nullptr;
  }
  auto histogram = histograms + batchId * NUM_BUCKETS;
  auto countHistogram = countHistograms + batchId * NUM_BUCKETS;
  // The last CTA reuses this as AccT[NUM_BUCKETS] (8 KB), as FlashInfer's kernel reuses its
  // uint64 histogram.
  __shared__ uint64_t histogramSmem[NUM_BUCKETS];
  __shared__ IdxT countHistogramSmem[NUM_BUCKETS];
  filterAndHistogramNativeAtomics(
      inBuf,
      outBuf,
      previousLen,
      counter,
      histogram,
      countHistogram,
      reinterpret_cast<uint32_t*>(histogramSmem),
      countHistogramSmem,
      pass);
  __syncthreads();
  __threadfence();
  bool isLastBlock = false;
  if (threadIdx.x == 0) {
    uint32_t finished = atomicInc(&counter->finishedBlockCnt, gridDim.x - 1);
    isLastBlock = (finished == (gridDim.x - 1));
  }
  if (__syncthreads_or(isLastBlock)) {
    AccT* histValueSmem = reinterpret_cast<AccT*>(histogramSmem);
    if constexpr (IsDeterministic) {
      for (int i = threadIdx.x; i < NUM_BUCKETS; i += blockDim.x) {
        uint64_t value = static_cast<uint64_t>(histogram[i]);
        IdxT count = countHistogram[i];
        if (count != 0) {
          uint32_t sb = calcStartBit<T>(pass);
          uint32_t bv = counter->kthValueBits;
          if (pass == 0) bv = i << sb;
          histValueSmem[i] =
              calcFloatValue(static_cast<uint32_t>(count), calcExponent(twiddleOut<T>(bv, false)), value);
        } else {
          histValueSmem[i] = 0.0f;
        }
      }
      __syncthreads();
    }
    constexpr int WARP_SIZE = 32;
    constexpr int WARP_COUNT = NUM_BUCKETS / WARP_SIZE;
    namespace cg = cooperative_groups;
    cg::thread_block block = cg::this_thread_block();
    cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
    AccT* histPtr = IsDeterministic ? histValueSmem : reinterpret_cast<AccT*>(histogram);
    __shared__ AccT warpSum[WARP_COUNT];
    __shared__ cuda::atomic<AccT, cuda::thread_scope_block> blockSum;
    if constexpr (BITS_PER_PASS != 11) {
      for (int i = threadIdx.x; i < NUM_BUCKETS; i += BLOCK_SIZE)
        warpSum[i] = 0;
      __syncthreads();
    }
    for (int i = threadIdx.x; i < NUM_BUCKETS; i += BLOCK_SIZE)
      reduce_store_async(warp, warpSum + i / WARP_SIZE, histPtr[i], cg::plus<float>{});
    __syncthreads();
    if (threadIdx.x < WARP_SIZE) {
      reduce_store_async(warp, blockSum, warpSum[threadIdx.x], cg::plus<float>{});
      if constexpr (BITS_PER_PASS == 11)
        reduce_update_async(warp, blockSum, warpSum[threadIdx.x + WARP_SIZE], cg::plus<float>{});
    }
    __syncthreads();
    if (pass == 0) currentSum = blockSum * counter->p;
    if (threadIdx.x == 0) {
      AccT prev = 0;
      int targetStep = 0;
      for (int i = 0; i < WARP_COUNT; i++) {
        if (warpSum[i]) {
          targetStep = i;
          if ((prev + warpSum[i]) >= currentSum) break;
          prev += warpSum[i];
        }
      }
      int targetIdx = 0;
      for (int i = targetStep * WARP_SIZE; i < NUM_BUCKETS; i++) {
        if (countHistogram[i]) {
          targetIdx = i;
          if ((prev + histPtr[i]) >= currentSum) break;
          prev += histPtr[i];
        }
      }
      counter->sum = currentSum - prev;
      counter->len = countHistogram[targetIdx];
      typename cub::Traits<T>::UnsignedBits bucket = targetIdx;
      counter->kthValueBits |= bucket << calcStartBit<T>(pass);
    }
    __syncthreads();
    if (pass != NUM_PASSES<T> - 1) {
      for (int i = threadIdx.x; i < NUM_BUCKETS; i += blockDim.x) {
        histogram[i] = 0;
        countHistogram[i] = 0;
      }
    }
    if (threadIdx.x == 0) {
      counter->previousLen = currentLen;
      counter->filterCnt = 0;
    }
  }
}

}  // namespace air_native
}  // namespace top_p_multi_cta
}  // namespace sglang
