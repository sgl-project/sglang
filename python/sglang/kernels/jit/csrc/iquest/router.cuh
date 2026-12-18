// SPDX-License-Identifier: Apache-2.0
#pragma once

/**
 * \brief Split-precision BF16-MMA MoE router for IQuest-Q1:
 *        FP32 logits = x [T, K] BF16 @ w [N, K] FP32, top-8, softmax over top-8.
 *
 * Two PDL-chained launches replace the BF16->FP32 upcast, cuBLAS FP32 GEMM,
 * and separate TopK + softmax kernel:
 *
 * 1. MMA GEMM: each FP32 router weight is decomposed offline into hi + lo BF16
 *    halves (w = hi + lo to ~16 significant bits), so every BF16 * BF16 product
 *    is exact in FP32 and accumulates on tensor cores (mma.sync m16n8k16).
 *    w_img stores the pre-packed A-fragment layout [split, block, k16, hi/lo,
 *    warp] (512 bytes per warp, 16-byte aligned per lane). Each CTA writes its
 *    K-split partial logits directly with no atomic reduction.
 *
 * 2. Select: one warp per row. Lane l reads experts 4l..4l+3 and
 *    128+4l..128+4l+3 across splits in fixed split order, sorts its 8 local
 *    candidates, and runs 8 warp-wide reductions to pick the top-8 in
 *    descending logit order (lowest expert id wins ties), followed by
 *    normalized softmax in rank order.
 *
 * Summation order per row depends only on K and kSplitK, never on batch size T
 * or row position, so outputs are batch-invariant.
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

struct IQuestRouterMmaParams {
  const uint16_t* __restrict__ x;  // BF16 [T, K]
  const uint16_t* __restrict__ w;  // Packed hi/lo BF16 A-fragment image
  float* __restrict__ partials;    // FP32 [kSplitK, T, N]
  int num_tokens;
};

struct IQuestRouterSelectParams {
  const float* __restrict__ partials;
  int* __restrict__ ids;        // [T, 8]
  float* __restrict__ weights;  // [T, 8]
  int num_tokens;
};

SGL_DEVICE uint32_t iquest_smem_addr(const void* ptr) {
  uint32_t r;
  asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(r) : "l"(ptr));
  return r;
}

template <int kK, int kN, int kSplitK, int kWarps, int kChunks, bool kUsePDL>
__global__ void __launch_bounds__(kWarps * 32)
    iquest_router_mma_kernel(const __grid_constant__ IQuestRouterMmaParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int kThreads = kWarps * 32;
  constexpr int kCols = kK / kSplitK;
  constexpr int kPacks16 = kCols / 16;
  constexpr int kNTile = kWarps * 16;
  constexpr int kNBlocks = kN / kNTile;
  constexpr int kMTile = kChunks * 8;
  constexpr int kBytesPerTile = kPacks16 * 2 * kWarps * 512;
  static_assert(kK % kSplitK == 0 && kCols % 16 == 0 && kN % kNTile == 0);

  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int split = blockIdx.x;
  const int block = blockIdx.y;
  const int first_row = blockIdx.z * kMTile;
  const int rows = min(kMTile, p.num_tokens - first_row);

  // Load weight fragments before the PDL wait so latency overlaps the producer.
  uint4 a[kPacks16 * 2];
  const auto* base = reinterpret_cast<const uint8_t*>(p.w) +
                     static_cast<int64_t>(split * kNBlocks + block) * kBytesPerTile + warp * 512 + lane * 16;
#pragma unroll
  for (int j = 0; j < kPacks16 * 2; ++j) {
    a[j] = __ldg(reinterpret_cast<const uint4*>(base + j * kWarps * 512));
  }

  device::PDLTriggerSecondary<kUsePDL>();
  device::PDLWaitPrimary<kUsePDL>();

  constexpr int kXPacks = kCols / 8;
  __shared__ __align__(16) uint4 x_s[kMTile * kXPacks];
  const int first_col = split * kCols;
  for (int i = threadIdx.x; i < rows * kXPacks; i += kThreads) {
    const int row = i / kXPacks;
    const int pack = i - row * kXPacks;
    x_s[row * kXPacks + pack] =
        __ldg(reinterpret_cast<const uint4*>(p.x + static_cast<int64_t>(first_row + row) * kK + first_col + pack * 8));
  }
  __syncthreads();

  float acc[kChunks][4];
#pragma unroll
  for (int t = 0; t < kChunks; ++t) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc[t][i] = 0.0f;
    }
  }

  // ldmatrix.x2 loads two 8x8 tiles: lanes 0-7 supply rows of the first k-half,
  // lanes 8-15 supply rows of the second. Clamp out-of-range rows to rows - 1;
  // those outputs are never stored.
  uint32_t xa[kChunks];
  const uint32_t x_base = iquest_smem_addr(x_s);
#pragma unroll
  for (int t = 0; t < kChunks; ++t) {
    int row = t * 8 + (lane & 7);
    row = row < rows ? row : rows - 1;
    xa[t] = x_base + (row * kCols + ((lane >> 3) & 1) * 8) * 2;
  }
#pragma unroll
  for (int j = 0; j < kPacks16; ++j) {
    uint32_t b[kChunks][2];
#pragma unroll
    for (int t = 0; t < kChunks; ++t) {
      asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                   : "=r"(b[t][0]), "=r"(b[t][1])
                   : "r"(xa[t] + j * 32));
    }
#pragma unroll
    for (int part = 0; part < 2; ++part) {
      const uint4 w = a[j * 2 + part];
#pragma unroll
      for (int t = 0; t < kChunks; ++t) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(acc[t][0]), "+f"(acc[t][1]), "+f"(acc[t][2]), "+f"(acc[t][3])
            : "r"(w.x), "r"(w.y), "r"(w.z), "r"(w.w), "r"(b[t][0]), "r"(b[t][1]));
      }
    }
  }

  // Lane l holds experts (l >> 2) and (l >> 2) + 8 of its warp, and tokens
  // 2 * (l & 3) and 2 * (l & 3) + 1 of each 8-row chunk.
  float* out = p.partials + static_cast<int64_t>(split) * p.num_tokens * kN;
  const int g = lane >> 2;
  const int tq = lane & 3;
#pragma unroll
  for (int t = 0; t < kChunks; ++t) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int row = t * 8 + 2 * tq + (i & 1);
      if (row < rows) {
        const int expert = block * kNTile + warp * 16 + g + 8 * (i >> 1);
        out[static_cast<int64_t>(first_row + row) * kN + expert] = acc[t][i];
      }
    }
  }
#else
  (void)p;
  __trap();
#endif
}

namespace iquest_select {

constexpr int kTopK = 8;
constexpr float kSelectedMask = -3.0e38f;

SGL_DEVICE unsigned ordered_key(float value) {
  unsigned bits = __float_as_uint(value);
  if ((bits & 0x7fffffffu) == 0) {
    bits = 0;  // Treat -0.0f and +0.0f as equal.
  }
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

}  // namespace iquest_select

template <int kN, int kSplitK, int kRowsPerCTA, bool kUsePDL>
__global__ void __launch_bounds__(kRowsPerCTA * 32)
    iquest_router_select_kernel(const __grid_constant__ IQuestRouterSelectParams p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  using namespace iquest_select;
  static_assert(kN == 256, "lane l owns experts 4l..4l+3 and 128+4l..128+4l+3");
  const int row = blockIdx.x * kRowsPerCTA + threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  if (row >= p.num_tokens) {
    return;
  }
  constexpr unsigned kMask = 0xffffffffu;

  device::PDLWaitPrimary<kUsePDL>();

  float4 lo[kSplitK];
  float4 hi[kSplitK];
  const float* row0 = p.partials + static_cast<int64_t>(row) * kN;
  const int64_t split_stride = static_cast<int64_t>(p.num_tokens) * kN;
#pragma unroll
  for (int s = 0; s < kSplitK; ++s) {
    lo[s] = __ldg(reinterpret_cast<const float4*>(row0 + s * split_stride + lane * 4));
    hi[s] = __ldg(reinterpret_cast<const float4*>(row0 + s * split_stride + 128 + lane * 4));
  }
  float v[8] = {lo[0].x, lo[0].y, lo[0].z, lo[0].w, hi[0].x, hi[0].y, hi[0].z, hi[0].w};
#pragma unroll
  for (int s = 1; s < kSplitK; ++s) {
    v[0] += lo[s].x;
    v[1] += lo[s].y;
    v[2] += lo[s].z;
    v[3] += lo[s].w;
    v[4] += hi[s].x;
    v[5] += hi[s].y;
    v[6] += hi[s].z;
    v[7] += hi[s].w;
  }

  int e[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    e[j] = (j < 4) ? lane * 4 + j : 128 + lane * 4 + (j - 4);
  }

#define IQUEST_CE(a, b)                                             \
  {                                                                 \
    const bool sw = (v[b] > v[a]) || (v[b] == v[a] && e[b] < e[a]); \
    const float tv = sw ? v[b] : v[a];                              \
    const float uv = sw ? v[a] : v[b];                              \
    const int te = sw ? e[b] : e[a];                                \
    const int ue = sw ? e[a] : e[b];                                \
    v[a] = tv;                                                      \
    v[b] = uv;                                                      \
    e[a] = te;                                                      \
    e[b] = ue;                                                      \
  }
  IQUEST_CE(0, 1)
  IQUEST_CE(2, 3)
  IQUEST_CE(4, 5)
  IQUEST_CE(6, 7)
  IQUEST_CE(0, 2)
  IQUEST_CE(1, 3)
  IQUEST_CE(4, 6)
  IQUEST_CE(5, 7)
  IQUEST_CE(1, 2)
  IQUEST_CE(5, 6)
  IQUEST_CE(0, 4)
  IQUEST_CE(1, 5)
  IQUEST_CE(2, 6)
  IQUEST_CE(3, 7)
  IQUEST_CE(2, 4)
  IQUEST_CE(3, 5)
  IQUEST_CE(1, 2)
  IQUEST_CE(3, 4)
  IQUEST_CE(5, 6)
#undef IQUEST_CE

  // Lane t holds rank t's winner. Compute one exp per lane and sum in
  // descending rank order.
  int selected_id = kN;
  float top_value = 0.0f;
  float own_value = 0.0f;
#pragma unroll
  for (int t = 0; t < kTopK; ++t) {
    const unsigned key = ordered_key(v[0]);
    const unsigned max_key = __reduce_max_sync(kMask, key);
    const int candidate = key == max_key ? e[0] : kN;
    const int winner = __reduce_min_sync(kMask, candidate);
    const int owner = winner < 128 ? winner / 4 : (winner - 128) / 4;
    const float value = __shfl_sync(kMask, v[0], owner);
    if (t == 0) {
      top_value = value;
    }
    if (lane == t) {
      selected_id = winner;
      own_value = value;
    }
    if (lane == owner) {
#pragma unroll
      for (int k = 0; k < 7; ++k) {
        v[k] = v[k + 1];
        e[k] = e[k + 1];
      }
      v[7] = kSelectedMask;
      e[7] = kN;
    }
  }
  const float probability = expf(own_value - top_value);
  float sum = 0.0f;
#pragma unroll
  for (int t = 0; t < kTopK; ++t) {
    sum += __shfl_sync(kMask, probability, t);
  }
  if (lane < kTopK) {
    const int64_t out_offset = static_cast<int64_t>(row) * kTopK + lane;
    p.ids[out_offset] = selected_id;
    p.weights[out_offset] = probability / sum;
  }
#else
  (void)p;
  __trap();
#endif
}

template <int kK, int kN, int kSplitK, int kWarps, int kChunks, int kRowsPerCTA, bool kUsePDL>
struct IQuestRouterMma {
  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w_img,
      const tvm::ffi::TensorView partials,
      const tvm::ffi::TensorView ids,
      const tvm::ffi::TensorView weights) {
    using namespace host;

    auto T = SymbolicSize{"num_tokens"};
    auto K = SymbolicSize{"hidden_size"};
    K.set_value(kK);
    auto N = SymbolicSize{"num_experts"};
    N.set_value(kN);
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({T, K}).with_dtype<bf16_t>().with_device(device_).verify(x);
    TensorMatcher({-1}).with_dtype<bf16_t>().with_device(device_).verify(w_img);
    TensorMatcher({-1, T, N}).with_dtype<fp32_t>().with_device(device_).verify(partials);
    TensorMatcher({T, 8}).with_dtype<int32_t>().with_device(device_).verify(ids);
    TensorMatcher({T, 8}).with_dtype<fp32_t>().with_device(device_).verify(weights);

    const auto num_tokens = static_cast<int>(T.unwrap());
    RuntimeCheck(partials.size(0) == kSplitK, "partials must be [", kSplitK, ", T, N]");
    RuntimeCheck(w_img.size(0) == static_cast<int64_t>(kK) * kN * 2, "w_img must hold hi and lo");
    if (num_tokens == 0) {
      return;
    }
    RuntimeCheck(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "x must be 16-byte aligned");
    RuntimeCheck(reinterpret_cast<uintptr_t>(w_img.data_ptr()) % 16 == 0, "w_img must be 16-byte aligned");
    RuntimeCheck(reinterpret_cast<uintptr_t>(partials.data_ptr()) % 16 == 0, "partials must be 16-byte aligned");

    const auto dev = device_.unwrap();
    const auto gemm = IQuestRouterMmaParams{
        .x = static_cast<const uint16_t*>(x.data_ptr()),
        .w = static_cast<const uint16_t*>(w_img.data_ptr()),
        .partials = static_cast<float*>(partials.data_ptr()),
        .num_tokens = num_tokens,
    };
    const dim3 gemm_grid(kSplitK, kN / (kWarps * 16), div_ceil(num_tokens, kChunks * 8));
    LaunchKernel(gemm_grid, kWarps * 32, dev)
        .enable_pdl(kUsePDL)(iquest_router_mma_kernel<kK, kN, kSplitK, kWarps, kChunks, kUsePDL>, gemm);

    const auto select = IQuestRouterSelectParams{
        .partials = static_cast<const float*>(partials.data_ptr()),
        .ids = static_cast<int*>(ids.data_ptr()),
        .weights = static_cast<float*>(weights.data_ptr()),
        .num_tokens = num_tokens,
    };
    LaunchKernel(dim3(div_ceil(num_tokens, kRowsPerCTA)), kRowsPerCTA * 32, dev)
        .enable_pdl(kUsePDL)(iquest_router_select_kernel<kN, kSplitK, kRowsPerCTA, kUsePDL>, select);
  }
};

}  // namespace sglang
