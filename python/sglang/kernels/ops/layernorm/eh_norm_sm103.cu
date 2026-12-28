// SPDX-License-Identifier: Apache-2.0
// Dual-half parallel SM103 CUDA Fused EH RMSNorm kernel (H=4096 BF16).
//
// Design:
//   1. Runs enorm (inputs_embeds) and hnorm (previous_hidden) concurrently in
//      two halves of the same CTA, reducing CTA barriers from four sequential
//      __syncthreads() calls down to one __syncthreads().
//   2. Uses 128-bit uint4 (8x BF16 = 4x bfloat162) vectorized loads and stores
//      with FP32 variance accumulation and RN BF16 conversion (<= 1 ULP vs
//      FP32).
//   3. Runs without Programmatic Dependent Launch (PDL) to avoid stalling SM
//      slots behind an upstream embedding AllReduce.

#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>

namespace {

constexpr int kHidden = 4096;
constexpr int kVecElems = 8; // 16B uint4 = 8x bf16 = 4x __nv_bfloat162

__device__ __forceinline__ float warp_reduce_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 16);
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}

// Dual-half CTA: kHalfWarps warps normalize `embeds`, kHalfWarps warps
// simultaneously normalize `previous_hidden`. Total block = 2 * kHalfWarps
// * 32. kGather: half 0 reads row ids[row] of the embedding table (`embeds` =
// table base, `embeds_stride` = its row stride) instead of a gathered [M, 4096]
// embeds tensor: the F.embedding gather (and its id cast) folded in. The loaded
// values are the same bf16 table rows, so the output is bit-identical to gather
// + kernel.
template <int kHalfWarps, int kGather>
__global__ __launch_bounds__(kHalfWarps * 64) void eh_norm_sm103_bf16_kernel(
    const __nv_bfloat16 *__restrict__ embeds, const void *__restrict__ ids,
    const __nv_bfloat16 *__restrict__ previous_hidden,
    const __nv_bfloat16 *__restrict__ enorm_weight,
    const __nv_bfloat16 *__restrict__ hnorm_weight,
    __nv_bfloat16 *__restrict__ output, int64_t embeds_stride,
    int64_t prev_stride, int64_t output_stride, float eps) {
  constexpr int kHalfThreads = kHalfWarps * 32;
  constexpr int kTotalVecs = kHidden / kVecElems; // 512
  static_assert(kTotalVecs % kHalfThreads == 0);
  constexpr int kVecsPerThread = kTotalVecs / kHalfThreads;

  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int half_id = tid / kHalfThreads; // 0 = embeds, 1 = previous_hidden
  const int local_tid = tid - half_id * kHalfThreads;
  const int local_warp = local_tid >> 5;
  const int lane = local_tid & 31;

  int64_t erow = row;
  if constexpr (kGather == 1) {
    erow = static_cast<int64_t>(reinterpret_cast<const int32_t *>(ids)[row]);
  } else if constexpr (kGather == 2) {
    erow = reinterpret_cast<const int64_t *>(ids)[row];
  }
  const __nv_bfloat16 *x_row = (half_id == 0)
                                   ? (embeds + erow * embeds_stride)
                                   : (previous_hidden + row * prev_stride);
  const __nv_bfloat16 *w_ptr = (half_id == 0) ? enorm_weight : hnorm_weight;
  __nv_bfloat16 *out_row = output + row * output_stride + half_id * kHidden;

  const uint4 *x_v = reinterpret_cast<const uint4 *>(x_row);
  const uint4 *w_v = reinterpret_cast<const uint4 *>(w_ptr);
  uint4 *o_v = reinterpret_cast<uint4 *>(out_row);

  uint4 x_reg[kVecsPerThread];
  uint4 w_reg[kVecsPerThread];
  float sum_sq = 0.0f;

#pragma unroll
  for (int i = 0; i < kVecsPerThread; ++i) {
    const int vid = local_tid + i * kHalfThreads;
    x_reg[i] = x_v[vid];
    w_reg[i] = w_v[vid];

    const __nv_bfloat162 *x2 =
        reinterpret_cast<const __nv_bfloat162 *>(&x_reg[i]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 f = __bfloat1622float2(x2[j]);
      sum_sq = fmaf(f.x, f.x, sum_sq);
      sum_sq = fmaf(f.y, f.y, sum_sq);
    }
  }

  sum_sq = warp_reduce_sum(sum_sq);

  __shared__ float smem[2][kHalfWarps];
  if (lane == 0) {
    smem[half_id][local_warp] = sum_sq;
  }
  __syncthreads();

  float total_sq = 0.0f;
#pragma unroll
  for (int w = 0; w < kHalfWarps; ++w) {
    total_sq += smem[half_id][w];
  }
  const float rstd =
      rsqrtf(total_sq * (1.0f / static_cast<float>(kHidden)) + eps);

#pragma unroll
  for (int i = 0; i < kVecsPerThread; ++i) {
    const __nv_bfloat162 *x2 =
        reinterpret_cast<const __nv_bfloat162 *>(&x_reg[i]);
    const __nv_bfloat162 *w2 =
        reinterpret_cast<const __nv_bfloat162 *>(&w_reg[i]);
    uint4 out_u4;
    __nv_bfloat162 *o2 = reinterpret_cast<__nv_bfloat162 *>(&out_u4);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 xf = __bfloat1622float2(x2[j]);
      float2 wf = __bfloat1622float2(w2[j]);
      o2[j] = __float22bfloat162_rn(
          make_float2(xf.x * rstd * wf.x, xf.y * rstd * wf.y));
    }
    const int vid = local_tid + i * kHalfThreads;
    o_v[vid] = out_u4;
  }
}

template <int kGather>
void launch_eh_norm(int M, int64_t half_warps, cudaStream_t stream,
                    const __nv_bfloat16 *e_ptr, const void *ids,
                    const __nv_bfloat16 *p_ptr, const __nv_bfloat16 *ew_ptr,
                    const __nv_bfloat16 *hw_ptr, __nv_bfloat16 *o_ptr,
                    int64_t se, int64_t sp, int64_t so, float eps_f) {
  if (half_warps == 2) {
    eh_norm_sm103_bf16_kernel<2, kGather><<<M, 128, 0, stream>>>(
        e_ptr, ids, p_ptr, ew_ptr, hw_ptr, o_ptr, se, sp, so, eps_f);
  } else if (half_warps == 4) {
    eh_norm_sm103_bf16_kernel<4, kGather><<<M, 256, 0, stream>>>(
        e_ptr, ids, p_ptr, ew_ptr, hw_ptr, o_ptr, se, sp, so, eps_f);
  } else if (half_warps == 8) {
    eh_norm_sm103_bf16_kernel<8, kGather><<<M, 512, 0, stream>>>(
        e_ptr, ids, p_ptr, ew_ptr, hw_ptr, o_ptr, se, sp, so, eps_f);
  } else {
    TORCH_CHECK(false, "eh_norm_sm103: half_warps must be 2, 4, or 8");
  }
}

} // namespace

void eh_norm_sm103_run(torch::Tensor embeds, torch::Tensor previous_hidden,
                       torch::Tensor enorm_weight, torch::Tensor hnorm_weight,
                       torch::Tensor output, double eps, int64_t half_warps) {
  TORCH_CHECK(embeds.is_cuda() && embeds.scalar_type() == torch::kBFloat16,
              "embeds must be CUDA bf16");
  TORCH_CHECK(previous_hidden.is_cuda() &&
                  previous_hidden.scalar_type() == torch::kBFloat16,
              "prev must be CUDA bf16");
  TORCH_CHECK(enorm_weight.is_cuda() &&
                  enorm_weight.scalar_type() == torch::kBFloat16,
              "enorm_weight must be CUDA bf16");
  TORCH_CHECK(hnorm_weight.is_cuda() &&
                  hnorm_weight.scalar_type() == torch::kBFloat16,
              "hnorm_weight must be CUDA bf16");
  TORCH_CHECK(output.is_cuda() && output.scalar_type() == torch::kBFloat16,
              "output must be CUDA bf16");
  TORCH_CHECK(embeds.dim() == 2 && embeds.size(1) == kHidden,
              "embeds must be [M, 4096]");
  TORCH_CHECK(previous_hidden.sizes() == embeds.sizes(),
              "previous_hidden shape mismatch");
  TORCH_CHECK(output.size(0) == embeds.size(0) && output.size(1) == kHidden * 2,
              "output must be [M, 8192]");
  TORCH_CHECK(embeds.stride(1) == 1 && previous_hidden.stride(1) == 1 &&
                  output.stride(1) == 1,
              "inner stride must be 1");

  const int M = static_cast<int>(embeds.size(0));
  if (M == 0) {
    return;
  }

  cudaStream_t stream = at::cuda::getCurrentCUDAStream(embeds.device().index());
  const auto *e_ptr =
      reinterpret_cast<const __nv_bfloat16 *>(embeds.data_ptr());
  const auto *p_ptr =
      reinterpret_cast<const __nv_bfloat16 *>(previous_hidden.data_ptr());
  const auto *ew_ptr =
      reinterpret_cast<const __nv_bfloat16 *>(enorm_weight.data_ptr());
  const auto *hw_ptr =
      reinterpret_cast<const __nv_bfloat16 *>(hnorm_weight.data_ptr());
  auto *o_ptr = reinterpret_cast<__nv_bfloat16 *>(output.data_ptr());

  const int64_t se = embeds.stride(0);
  const int64_t sp = previous_hidden.stride(0);
  const int64_t so = output.stride(0);
  const float eps_f = static_cast<float>(eps);

  launch_eh_norm<0>(M, half_warps, stream, e_ptr, nullptr, p_ptr, ew_ptr,
                    hw_ptr, o_ptr, se, sp, so, eps_f);
}

void eh_norm_sm103_gather_run(torch::Tensor ids, torch::Tensor table,
                              torch::Tensor previous_hidden,
                              torch::Tensor enorm_weight,
                              torch::Tensor hnorm_weight, torch::Tensor output,
                              double eps, int64_t half_warps) {
  TORCH_CHECK(ids.is_cuda() && ids.dim() == 1 && ids.is_contiguous(),
              "ids must be contiguous CUDA [M]");
  TORCH_CHECK(ids.scalar_type() == torch::kInt32 ||
                  ids.scalar_type() == torch::kInt64,
              "ids must be int32/int64");
  TORCH_CHECK(table.is_cuda() && table.scalar_type() == torch::kBFloat16 &&
                  table.dim() == 2 && table.size(1) == kHidden &&
                  table.stride(1) == 1,
              "table must be CUDA bf16 [V, 4096]");
  TORCH_CHECK(previous_hidden.is_cuda() &&
                  previous_hidden.scalar_type() == torch::kBFloat16 &&
                  previous_hidden.dim() == 2 &&
                  previous_hidden.size(1) == kHidden &&
                  previous_hidden.stride(1) == 1,
              "prev must be CUDA bf16 [M, 4096]");
  TORCH_CHECK(previous_hidden.size(0) == ids.size(0),
              "ids / previous_hidden rows mismatch");
  TORCH_CHECK(enorm_weight.scalar_type() == torch::kBFloat16 &&
                  hnorm_weight.scalar_type() == torch::kBFloat16,
              "norm weights must be bf16");
  TORCH_CHECK(output.scalar_type() == torch::kBFloat16 &&
                  output.size(0) == ids.size(0) &&
                  output.size(1) == kHidden * 2 && output.stride(1) == 1,
              "output must be bf16 [M, 8192]");
  const int M = static_cast<int>(ids.size(0));
  if (M == 0) {
    return;
  }
  cudaStream_t stream = at::cuda::getCurrentCUDAStream(table.device().index());
  const auto *t_ptr = reinterpret_cast<const __nv_bfloat16 *>(table.data_ptr());
  const auto *p_ptr =
      reinterpret_cast<const __nv_bfloat16 *>(previous_hidden.data_ptr());
  const auto *ew_ptr =
      reinterpret_cast<const __nv_bfloat16 *>(enorm_weight.data_ptr());
  const auto *hw_ptr =
      reinterpret_cast<const __nv_bfloat16 *>(hnorm_weight.data_ptr());
  auto *o_ptr = reinterpret_cast<__nv_bfloat16 *>(output.data_ptr());
  const float eps_f = static_cast<float>(eps);
  if (ids.scalar_type() == torch::kInt32) {
    launch_eh_norm<1>(M, half_warps, stream, t_ptr, ids.data_ptr(), p_ptr,
                      ew_ptr, hw_ptr, o_ptr, table.stride(0),
                      previous_hidden.stride(0), output.stride(0), eps_f);
  } else {
    launch_eh_norm<2>(M, half_warps, stream, t_ptr, ids.data_ptr(), p_ptr,
                      ew_ptr, hw_ptr, o_ptr, table.stride(0),
                      previous_hidden.stride(0), output.stride(0), eps_f);
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("eh_norm_sm103_run", &eh_norm_sm103_run,
        "SM103 dual-half parallel fused EH RMSNorm (H=4096 BF16)");
  m.def("eh_norm_sm103_gather_run", &eh_norm_sm103_gather_run,
        "Embedding gather (ids -> table rows) + SM103 dual-half fused EH "
        "RMSNorm (H=4096 BF16)");
}
