#pragma once

#include <cstdint>

#include "ggml-common.h"

// Q8 gemv
template <typename scalar_t, bool kUnitColStride = true>
static __global__ void quantize_q8_1(
    const scalar_t* __restrict__ x,
    void* __restrict__ vy,
    const int kx,
    const int kx_padded,
    const int64_t x_row_stride,
    const int64_t x_col_stride = 1) {
  const auto ix = blockDim.x * blockIdx.x + threadIdx.x;
  if (ix >= kx_padded) {
    return;
  }
  const auto iy = blockDim.y * blockIdx.y + threadIdx.y;
  const int64_t i_padded = static_cast<int64_t>(iy) * kx_padded + ix;

  block_q8_1* y = (block_q8_1*)vy;

  const int64_t ib = i_padded / QK8_1;  // block index
  const int iqs = i_padded % QK8_1;     // quant index

  const int64_t x_offset = kUnitColStride
                               ? static_cast<int64_t>(iy) * x_row_stride + ix
                               : static_cast<int64_t>(iy) * x_row_stride + static_cast<int64_t>(ix) * x_col_stride;
  const float xi = ix < kx ? static_cast<float>(x[x_offset]) : 0.0f;
  float amax = fabsf(xi);
  float sum = xi;

#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    amax = fmaxf(amax, SGLANG_SHFL_XOR_SYNC_WIDTH(uint32_t(-1), amax, mask, 32));
    sum += SGLANG_SHFL_XOR_SYNC_WIDTH(uint32_t(-1), sum, mask, 32);
  }

  const float d = amax / 127;
  const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

  y[ib].qs[iqs] = q;

  if (iqs > 0) {
    return;
  }

  y[ib].ds.x = __float2half(d);
  y[ib].ds.y = __float2half(sum);
}

template <typename scalar_t>
static void quantize_row_q8_1_cuda(
    const scalar_t* x,
    void* vy,
    const int kx,
    const int ky,
    const int64_t x_row_stride,
    const int64_t x_col_stride,
    cudaStream_t stream) {
  if (ky == 0 || kx == 0) {
    return;
  }
  const int64_t kx_padded = (static_cast<int64_t>(kx) + 512 - 1) / 512 * 512;
  const int block_num_x = (kx_padded + CUDA_QUANTIZE_BLOCK_SIZE - 1) / CUDA_QUANTIZE_BLOCK_SIZE;
  constexpr int MAX_BLOCK_SIZE = 65535;
  for (int off = 0; off < ky; off += MAX_BLOCK_SIZE) {
    const int num_blocks_y = std::min(ky, off + MAX_BLOCK_SIZE) - off;
    const dim3 num_blocks(block_num_x, num_blocks_y, 1);
    const dim3 block_size(CUDA_DEQUANTIZE_BLOCK_SIZE, 1, 1);
    const scalar_t* x_chunk = x + static_cast<int64_t>(off) * x_row_stride;
    int32_t* y_chunk = static_cast<int32_t*>(vy) + static_cast<int64_t>(off) * (kx_padded / 32 * 9);
    if (x_col_stride == 1) {
      quantize_q8_1<scalar_t, true>
          <<<num_blocks, block_size, 0, stream>>>(x_chunk, y_chunk, kx, kx_padded, x_row_stride);
    } else {
      quantize_q8_1<scalar_t, false>
          <<<num_blocks, block_size, 0, stream>>>(x_chunk, y_chunk, kx, kx_padded, x_row_stride, x_col_stride);
    }
  }
}

template <typename scalar_t>
static void quantize_row_q8_1_cuda(const scalar_t* x, void* vy, const int kx, const int ky, cudaStream_t stream) {
  quantize_row_q8_1_cuda<scalar_t>(x, vy, kx, ky, static_cast<int64_t>(kx), 1, stream);
}
