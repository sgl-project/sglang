/*
 * Copyright (c) 2022-2024, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Adapted from FlashInfer 0.7.3: visit the local permuted rows without changing FP8 arithmetic.
// Included after FlashInfer defines the DeepSeek activation traits and controls.
namespace sglang {

namespace activation = ::moe::dev::activation;

template <typename KernelParams>
__global__ void activationDeepSeekLocalRowsKernel(KernelParams params) {
  using Type = typename KernelParams::Type;
  int32_t constexpr NumTokensPerCta = KernelParams::NumTokensPerCta;
  using KernelTraits = activation::KernelTraits<NumTokensPerCta>;
  using MaxOp = typename KernelTraits::MaxOp;
  using PackedType = typename KernelTraits::PackedType;
  using BlockReduce = cub::BlockReduce<PackedType, activation::DEEP_SEEK_ACTIVATION_NUM_THREADS_PER_CTA>;

  __shared__ float s_scaleOutArr[NumTokensPerCta];
  __shared__ typename BlockReduce::TempStorage tempStorage;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if constexpr (KernelParams::UsePdl) {
    cudaTriggerProgrammaticLaunchCompletion();
    cudaGridDependencySynchronize();
  }
#endif

  float constexpr E4m3MaxVal{448.f};

  int32_t const totalNumPaddedTokens = params.totalNumPaddedTokens[0];
  float scale1Arr[NumTokensPerCta];
  float scale2Arr[NumTokensPerCta];
  float dataX1Arr[NumTokensPerCta];
  float dataX2Arr[NumTokensPerCta];
  float outArr[NumTokensPerCta];
  float absOutArr[NumTokensPerCta];
  int32_t permutedIdxArr[NumTokensPerCta];

  for (int32_t tokenCtaIdx = blockIdx.y * NumTokensPerCta; tokenCtaIdx < totalNumPaddedTokens;
       tokenCtaIdx += gridDim.y * NumTokensPerCta) {
    for (int32_t hiddenIdx = threadIdx.x + blockDim.x * blockIdx.x; hiddenIdx < params.innerDim / 2;
         hiddenIdx += blockDim.x * gridDim.x) {
#pragma unroll
      for (int32_t tokenInCtaIdx = 0; tokenInCtaIdx < NumTokensPerCta; tokenInCtaIdx++) {
        scale1Arr[tokenInCtaIdx] = 0.0f;
        scale2Arr[tokenInCtaIdx] = 0.0f;
        dataX1Arr[tokenInCtaIdx] = 0.0f;
        dataX2Arr[tokenInCtaIdx] = 0.0f;
        outArr[tokenInCtaIdx] = 0.0f;
        absOutArr[tokenInCtaIdx] = 0.0f;
        permutedIdxArr[tokenInCtaIdx] = -1;
      }
#pragma unroll
      for (int32_t tokenInCtaIdx = 0; tokenInCtaIdx < NumTokensPerCta; tokenInCtaIdx++) {
        int32_t const tokenIdx = tokenCtaIdx + tokenInCtaIdx;
        if (tokenIdx >= totalNumPaddedTokens) {
          break;
        }

        int32_t const permutedIdx = tokenIdx;
        permutedIdxArr[tokenInCtaIdx] = permutedIdx;
        if (permutedIdx == -1) {
          continue;
        }

        int64_t const baseIdx = (int64_t)permutedIdx * params.innerDim + hiddenIdx;

        int64_t const scale1Idx = (int64_t)permutedIdx + (int64_t)totalNumPaddedTokens * (hiddenIdx / 128);
        int64_t const scale2Idx =
            (int64_t)permutedIdx + (int64_t)totalNumPaddedTokens * ((hiddenIdx / 128) + (params.innerDim / 2 / 128));

        scale1Arr[tokenInCtaIdx] = params.inDqSfsPtr[scale1Idx];
        scale2Arr[tokenInCtaIdx] = params.inDqSfsPtr[scale2Idx];
        dataX1Arr[tokenInCtaIdx] = static_cast<float>(params.inPtr[baseIdx]);
        dataX2Arr[tokenInCtaIdx] = static_cast<float>(params.inPtr[baseIdx + params.innerDim / 2]);
      }

#pragma unroll
      for (int32_t tokenInCtaIdx = 0; tokenInCtaIdx < NumTokensPerCta; tokenInCtaIdx++) {
        float x1 = scale1Arr[tokenInCtaIdx] * dataX1Arr[tokenInCtaIdx];
        float x2 = scale2Arr[tokenInCtaIdx] * dataX2Arr[tokenInCtaIdx];
        int32_t const permutedIdx = permutedIdxArr[tokenInCtaIdx];
        float out = permutedIdx == -1 ? activation::silu(x2) * x1 : activation::gatedSilu(params, permutedIdx, x1, x2);
        outArr[tokenInCtaIdx] = out;
        absOutArr[tokenInCtaIdx] = fabsf(out);
      }

      auto absOutPacked = activation::packedTypeFromArray<PackedType, NumTokensPerCta>(absOutArr);
      auto aMaxPacked = BlockReduce(tempStorage).Reduce(absOutPacked, MaxOp{});
      auto aMaxArr = activation::arrayFromPackedType<PackedType, NumTokensPerCta>(aMaxPacked);

#pragma unroll
      for (int32_t tokenInCtaIdx = 0; tokenInCtaIdx < NumTokensPerCta; tokenInCtaIdx++) {
        if (threadIdx.x == 0) {
          auto const tokenIdx = tokenCtaIdx + tokenInCtaIdx;
          if (tokenIdx >= totalNumPaddedTokens) {
            break;
          }
          int32_t const permutedIdx = permutedIdxArr[tokenInCtaIdx];
          if (permutedIdx == -1) {
            continue;
          }
          float scaleOut = fmaxf(aMaxArr[tokenInCtaIdx] / E4m3MaxVal, std::numeric_limits<float>::min());
          s_scaleOutArr[tokenInCtaIdx] = scaleOut;
          int64_t const scaleOut_idx =
              (int64_t)permutedIdxArr[tokenInCtaIdx] + (int64_t)totalNumPaddedTokens * (hiddenIdx / 128);
          params.outDqSfsPtr[scaleOut_idx] = scaleOut;
        }
      }
      __syncthreads();

#pragma unroll
      for (int32_t tokenInCtaIdx = 0; tokenInCtaIdx < NumTokensPerCta; tokenInCtaIdx++) {
        auto const tokenIdx = tokenCtaIdx + tokenInCtaIdx;
        if (tokenIdx >= totalNumPaddedTokens) {
          break;
        }
        int32_t const permutedIdx = permutedIdxArr[tokenInCtaIdx];
        if (permutedIdx == -1) {
          continue;
        }
        float const scaleOut = s_scaleOutArr[tokenInCtaIdx];
        int64_t const outIdx = (int64_t)permutedIdx * (params.innerDim / 2) + hiddenIdx;
        params.outPtr[outIdx] = static_cast<Type>(outArr[tokenInCtaIdx] / scaleOut);
      }
    }
  }
}

}  // namespace sglang
