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
// AIR Top-P Renorm: radix-based top-p threshold finding + renormalization.
// Core algorithm from TensorRT-LLM's AIR Top-P (samplingAirTopPKernels.cu),
// adapted as a standalone header with no TRT-LLM dependencies.
//
// Modifications Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from FlashInfer v0.7.7 (https://github.com/flashinfer-ai/flashinfer, commit
// 7ac8e6a88583dbb9ca027ba25e1787a8305cfd08), include/flashinfer/air_top_p.cuh
// (AirTopPRenormProb up to its apply kernel). Changed by NVIDIA as described below. The
// FlashInfer NOTICE is reproduced in THIRD_PARTY_NOTICES in this directory.
//
// SGLANG_OPT_AIR_TOP_P_SPLIT_APPLY: FlashInfer's AIR top-p renorm with its last
// kernel split over many CTAs, bit-identical to flashinfer.sampling.top_p_renorm_probs.
//
// AirTopPRenormProb (flashinfer/air_top_p.cuh) runs an init kernel, three radix passes
// over all CTAs, then AirTopPRenormApplyKernel: ONE 1024-thread CTA per row sums the
// kept probs (thread t adds rows[t], rows[t + 1024], ... in order; cub BlockReduce over
// the 1024 partials) and rewrites the whole row. At vocab 262144 that one CTA streams
// 3 MB per row: ~95 us on GB300, at any row count up to the SM count.
//
// Here: the same init and radix kernels (the header's, compiled with FlashInfer's JIT
// flags like its sampling module), then
//   1. partial: grid (8, rows) x 128 threads = the apply kernel's 1024 threads per
//      row, each adding exactly the values the apply kernel's thread adds, in the
//      same order (loads batched 32 deep, adds in index order);
//   2. write: grid (splits, rows) x 1024 threads; every CTA reduces the row's 1024
//      partials with the same cub::BlockReduce<float, 1024>, forms the norm with the
//      same expression, and writes its slice of the row.
// Same values in the same order through the same reduction and the same expression
// under the same flags: the output equals the library's bit for bit (checked in L0).

#include <flashinfer/air_top_p.cuh>

#include "sampling_utils.h"
#include "tvm_ffi_utils.h"

using namespace flashinfer;
using namespace flashinfer::sampling::air_top_p;

namespace {

constexpr int kApplyThreads = 1024;  // AirTopPRenormApplyKernel's block size
constexpr int kPartialCtas = 8;
constexpr int kPartialThreads = kApplyThreads / kPartialCtas;
constexpr int kBatch = 32;  // loads in flight per thread before the ordered adds

template <typename T>
__global__ void AirApplyPartialKernel(T const* probs, Counter<T>* counters, float* partials,
                                      int vocabSize) {
  int const batchId = blockIdx.y;
  int const tid = blockIdx.x * blockDim.x + threadIdx.x;  // the apply kernel's thread
  T const threshold = twiddleOut<T>(counters[batchId].kthValueBits, false);
  T const* row = probs + batchId * vocabSize;
  float threadSum = 0.0f;
  int i = tid;
  for (; i + (kBatch - 1) * kApplyThreads < vocabSize; i += kBatch * kApplyThreads) {
    T vals[kBatch];
#pragma unroll
    for (int j = 0; j < kBatch; ++j) vals[j] = row[i + j * kApplyThreads];
#pragma unroll
    for (int j = 0; j < kBatch; ++j)
      if (vals[j] >= threshold) threadSum += static_cast<float>(vals[j]);
  }
  for (; i < vocabSize; i += kApplyThreads) {
    T val = row[i];
    if (val >= threshold) threadSum += static_cast<float>(val);
  }
  partials[batchId * kApplyThreads + tid] = threadSum;
}

template <typename T>
__global__ void AirApplyWriteKernel(T const* probs, T* renormedProbs, Counter<T>* counters,
                                    float const* partials, int vocabSize, int sliceLen) {
  int const batchId = blockIdx.y;
  int const tid = threadIdx.x;
  T const threshold = twiddleOut<T>(counters[batchId].kthValueBits, false);
  float threadSum = partials[batchId * kApplyThreads + tid];
  typedef cub::BlockReduce<float, 1024> BlockReduce;
  __shared__ typename BlockReduce::TempStorage temp;
  float totalSum = BlockReduce(temp).Sum(threadSum);
  __shared__ float sharedNorm;
  if (tid == 0) sharedNorm = (totalSum > 1e-8f) ? (1.0f / totalSum) : 1.0f;
  __syncthreads();
  float norm = sharedNorm;
  int const begin = blockIdx.x * sliceLen;
  int const end = min(begin + sliceLen, vocabSize);
  for (int i = begin + tid; i < end; i += blockDim.x) {
    T val = probs[batchId * vocabSize + i];
    renormedProbs[batchId * vocabSize + i] =
        (val >= threshold) ? static_cast<T>(static_cast<float>(val) * norm) : static_cast<T>(0);
  }
}

}  // namespace

void air_top_p_renorm_split_apply(TensorView probs, TensorView renorm_probs,
                                  Optional<TensorView> maybe_top_p_arr, double top_p_val,
                                  TensorView workspace, TensorView partials,
                                  int64_t write_splits) {
  CHECK_INPUT(probs);
  CHECK_DIM(2, probs);
  unsigned int batch_size = probs.size(0);
  unsigned int vocab_size = probs.size(1);
  check_tensor_param(maybe_top_p_arr, probs);
  TVM_FFI_ICHECK(vocab_size >= NUM_BUCKETS) << "vocab below the AIR radix range";
  ffi::CUDADeviceGuard device_guard(probs.device().device_id);
  auto stream = get_stream(probs.device());
  float* top_p_arr =
      maybe_top_p_arr.has_value() ? static_cast<float*>(maybe_top_p_arr.value().data_ptr()) : nullptr;
  float* in = static_cast<float*>(probs.data_ptr());
  float* out = static_cast<float*>(renorm_probs.data_ptr());

  // AirTopPRenormProb<true, float> up to its apply kernel, verbatim.
  using DType = float;
  using HisT_ = HisT<true, DType>;
  int dev, smCnt;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&smCnt, cudaDevAttrMultiProcessorCount, dev);
  uint32_t blockNum = CalcAirTopPBlockNum<true, DType>(batch_size, vocab_size, smCnt);
  IdxT const bufLen = calcBufLen<DType>(vocab_size);
  auto align256 = [](size_t x) { return ((x + 255) / 256) * 256; };
  size_t countersSize = align256(sizeof(Counter<DType>) * batch_size);
  size_t histSize = align256(sizeof(HisT_) * NUM_BUCKETS * batch_size);
  size_t countHistSize = align256(sizeof(IdxT) * NUM_BUCKETS * batch_size);
  size_t buf1Size = align256(sizeof(DType) * bufLen * batch_size);
  uint8_t* ws = static_cast<uint8_t*>(workspace.data_ptr());
  Counter<DType>* counters = reinterpret_cast<Counter<DType>*>(ws);
  HisT_* histograms = reinterpret_cast<HisT_*>(ws + countersSize);
  IdxT* countHistograms = reinterpret_cast<IdxT*>(ws + countersSize + histSize);
  DType* buf1 = reinterpret_cast<DType*>(ws + countersSize + histSize + countHistSize);
  DType* buf2 = reinterpret_cast<DType*>(ws + countersSize + histSize + countHistSize + buf1Size);
  AirTopPRenormInitKernel<DType, HisT_><<<batch_size, 256, 0, stream>>>(
      counters, vocab_size, in, top_p_arr, static_cast<float>(top_p_val), histograms,
      countHistograms);
  dim3 grid(blockNum, batch_size);
  constexpr int numPasses = NUM_PASSES<DType>;
  for (int pass = 0; pass < numPasses; ++pass) {
    AirTopPRenormRadixKernel<true, DType>
        <<<grid, BLOCK_SIZE, 0, stream>>>(counters, histograms, countHistograms, pass, buf1, buf2);
  }

  float* part = static_cast<float*>(partials.data_ptr());
  AirApplyPartialKernel<DType><<<dim3(kPartialCtas, batch_size), kPartialThreads, 0, stream>>>(
      in, counters, part, vocab_size);
  int splits = static_cast<int>(write_splits);
  int sliceLen = (vocab_size + splits - 1) / splits;
  AirApplyWriteKernel<DType><<<dim3(splits, batch_size), kApplyThreads, 0, stream>>>(
      in, out, counters, part, vocab_size, sliceLen);
  cudaError_t status = cudaGetLastError();
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "air_top_p_renorm_split_apply failed: " << cudaGetErrorString(status);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(air_top_p_renorm_split_apply, air_top_p_renorm_split_apply);
