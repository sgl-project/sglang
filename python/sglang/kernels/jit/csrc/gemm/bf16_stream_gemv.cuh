/**
 * \brief Single-token BF16 GEMV that starts streaming its weights before its input is ready.
 *
 *   y[n] = sum_k w[n, k] * x[k]   (FP32 accumulation, stored as TOut)
 *
 * A CTA owns kGroups output rows and holds its whole weight tile in registers. The tile is loaded before
 * griddepcontrol.wait, so the reads overlap the producer of x. Weights must therefore be constant.
 *
 * Prologues run inside every CTA, so the kernel depends directly on the previous GEMV:
 *   BF16_X:           x is the BF16 input.
 *   SCALED_X:         y is scaled by rsqrt(sum(squares) / K + eps), which finishes the RMSNorm that RESIDUAL_NORM
 *                     started in the previous GEMV.
 *   SCALED_HEADS:     each 128-column head of x is scaled this way, from 16 partial sums per head.
 *   RESIDUAL_RMSNORM: h = residual + delta, x = h * rsqrt(mean(h^2) + eps) * (1 + norm_weight), in FP32.
 *                     h goes to residual_out, which must not alias residual: other CTAs still read it.
 *
 * Epilogues, applied in FP32 before the store:
 *   NONE:          out[n] = y[n]
 *   SWIGLU:        w stacks [gate, up], out[n] = silu(gate_y[n]) * up_y[n], n < N / 2
 *   CONV1D_SILU:   rows below conv_dim run one step of a depthwise causal conv of width 4,
 *                  out[n] = silu(c[n, 0..2] . tail[n, 0..2] + c[n, 3] * y[n]), and shift y[n] into tail[n].
 *                  The remaining rows behave as NONE.
 *   RESIDUAL_NORM: residual_out[n] += y[n], h = residual_out[n], out[n] = h * (1 + norm_weight[n]), and
 *                  squares_out[block] = sum(h^2) over the rows of the block.
 */
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/activation.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <cstdint>
#include <type_traits>

namespace sglang {

// Mirrored by name in ops/gemm/bf16_stream_gemv.py.
enum class GemvPrologue { BF16_X, SCALED_X, SCALED_HEADS, RESIDUAL_RMSNORM };
enum class GemvEpilogue { NONE, SWIGLU, CONV1D_SILU, RESIDUAL_NORM };
using enum GemvPrologue;
using enum GemvEpilogue;

struct StreamGemvParams {
  const bf16_t* __restrict__ x;            // x, or the residual delta, which may be null
  const fp32_t* __restrict__ squares;      // [num_squares], or [K / 128, 16] for SCALED_HEADS
  const fp32_t* __restrict__ residual;     // [K]
  const fp32_t* __restrict__ norm_weight;  // [K] for RESIDUAL_RMSNORM, [N] for RESIDUAL_NORM
  fp32_t* __restrict__ residual_out;       // [K], or [N] updated in place by RESIDUAL_NORM
  const bf16_t* __restrict__ w;
  void* __restrict__ out;                  // TOut
  fp32_t* __restrict__ squares_out;        // [number of blocks]
  bf16_t* __restrict__ conv_tail;          // [conv_dim, 3], oldest first
  const fp32_t* __restrict__ conv_weight;  // [conv_dim, 4]
  uint32_t num_squares;
  uint32_t conv_dim;
  float eps;
};

namespace device::stream_gemv {

inline constexpr uint32_t kVec = 8;                      // BF16 values per 16-byte access
inline constexpr uint32_t kChunk = kVec * kWarpThreads;  // columns one warp covers per access
inline constexpr uint32_t kHeadDim = 128;
inline constexpr uint32_t kHeadParts = 16;  // partial sums of squares per head
using vec_t = AlignedVector<bf16x2_t, kVec / 2>;
using fvec_t = AlignedVector<fp32x2_t, 2>;

// Coherent load without an L1 fill. The clobber keeps it ahead of the PDL wait.
SGL_DEVICE vec_t load_weight(const bf16_t* ptr) {
  vec_t v;
  auto* r = reinterpret_cast<uint32_t*>(v.data());
  asm volatile("ld.global.L1::no_allocate.v4.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "l"(ptr)
               : "memory");
  return v;
}

SGL_DEVICE void prefetch_l2(const void* ptr) {
  asm volatile("prefetch.global.L2 [%0];" ::"l"(ptr) : "memory");
}

/// Stage h * (1 + norm_weight) in s_x and return this thread's part of sum(h^2). The caller scales y by the RMS.
template <uint32_t K, uint32_t kThreads>
SGL_DEVICE float stage_residual(const StreamGemvParams& params, fp32_t* s_x) {
  float sum = 0.0f;
  for (uint32_t i = threadIdx.x; i < K / kVec; i += kThreads) {
    fvec_t h[2], g[2];
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j) {
      h[j].load(params.residual, 2 * i + j);
      g[j].load(params.norm_weight, 2 * i + j);
    }
    if (params.x != nullptr) {
      vec_t d;
      d.load(params.x, i);
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        const auto df = cast<fp32x2_t>(d[j]);
        h[j / 2][j % 2].x += df.x;
        h[j / 2][j % 2].y += df.y;
      }
    }
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j) {
      if (blockIdx.x == 0 && params.residual_out != nullptr) h[j].store(params.residual_out, 2 * i + j);
#pragma unroll
      for (uint32_t e = 0; e < 2; ++e) {
        sum = fmaf(h[j][e].y, h[j][e].y, fmaf(h[j][e].x, h[j][e].x, sum));
        h[j][e].x = fmaf(h[j][e].x, g[j][e].x, h[j][e].x);
        h[j][e].y = fmaf(h[j][e].y, g[j][e].y, h[j][e].y);
      }
      h[j].store(s_x, 2 * i + j);
    }
  }
  return sum;
}

}  // namespace device::stream_gemv

template <
    uint32_t N,
    uint32_t K,
    uint32_t kGroups,
    uint32_t kSlices,
    GemvPrologue kPrologue,
    GemvEpilogue kEpilogue,
    bool kUsePDL,
    typename TOut>
__global__ void __launch_bounds__(kGroups* kSlices* device::kWarpThreads)
    bf16_stream_gemv_kernel(const __grid_constant__ StreamGemvParams params) {
  using namespace device;
  using namespace device::stream_gemv;
  using x_t = std::conditional_t<kPrologue == RESIDUAL_RMSNORM, fp32_t, bf16_t>;
  constexpr uint32_t kWarps = kGroups * kSlices;
  constexpr uint32_t kThreads = kWarps * kWarpThreads;
  constexpr uint32_t kSteps = K / kChunk / kSlices;
  constexpr uint32_t kParts = kEpilogue == SWIGLU ? 2 : 1;
  constexpr uint32_t kOut = N / kParts;
  __shared__ alignas(16) x_t s_x[K];
  __shared__ float s_sum[kGroups][kParts][kSlices];
  __shared__ float s_square[kWarps];
  __shared__ float s_scale[K / kHeadDim];

  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid % kWarpThreads;
  const uint32_t warp_id = tid / kWarpThreads;
  const uint32_t group = warp_id / kSlices;
  const uint32_t slice = warp_id % kSlices;
  const uint32_t row = blockIdx.x * kGroups + group;
  const uint32_t col = slice * kSteps * kChunk + lane * kVec;
  const bool valid = row < kOut;

  vec_t w[kParts][kSteps];
#pragma unroll
  for (uint32_t p = 0; p < kParts; ++p) {
    const auto* src = params.w + static_cast<int64_t>((valid ? row : 0) + p * kOut) * K + col;
#pragma unroll
    for (uint32_t s = 0; s < kSteps; ++s)
      w[p][s] = load_weight(src + s * kChunk);
  }
  if constexpr (kPrologue == RESIDUAL_RMSNORM) {
    if (blockIdx.x == 0) {
      for (uint32_t i = tid; i < K / kVec; i += kThreads)
        prefetch_l2(params.norm_weight + i * kVec);
    }
  }
  if constexpr (kEpilogue == RESIDUAL_NORM) {
    if (tid == 0) prefetch_l2(params.norm_weight + row);
  }
  if constexpr (kEpilogue == CONV1D_SILU) {
    const uint32_t n = blockIdx.x * kGroups + tid;
    if (tid < kGroups && n < params.conv_dim) {
      prefetch_l2(params.conv_weight + static_cast<int64_t>(n) * 4);
      prefetch_l2(params.conv_tail + static_cast<int64_t>(n) * 3);
    }
  }
  PDLWaitPrimary<kUsePDL>();
  PDLTriggerSecondary<kUsePDL>();

  if constexpr (kPrologue == RESIDUAL_RMSNORM) {
    const float sum = warp::reduce_sum(stage_residual<K, kThreads>(params, s_x));
    if (lane == 0) s_square[warp_id] = sum;
  } else {
    for (uint32_t i = tid; i < K / kVec; i += kThreads) {
      vec_t v;
      v.load(params.x, i);
      v.store(s_x, i);
    }
    if constexpr (kPrologue == SCALED_X) {
      float sum = 0.0f;
      for (uint32_t i = tid; i < params.num_squares; i += kThreads)
        sum += params.squares[i];
      sum = warp::reduce_sum(sum);
      if (lane == 0) s_square[warp_id] = sum;
    } else if constexpr (kPrologue == SCALED_HEADS) {
      for (uint32_t i = tid; i < K / kHeadDim * kHeadParts; i += kThreads) {
        const float sum = warp::reduce_sum<kHeadParts>(params.squares[i]);
        if (i % kHeadParts == 0) {
          s_scale[i / kHeadParts] = 1.0f / sqrtf(sum / static_cast<float>(kHeadDim) + params.eps);
        }
      }
    }
  }
  __syncthreads();

  float acc[kParts];
#pragma unroll
  for (uint32_t p = 0; p < kParts; ++p)
    acc[p] = 0.0f;
#pragma unroll
  for (uint32_t s = 0; s < kSteps; ++s) {
    fp32x2_t xs[kVec / 2];
    if constexpr (kPrologue != RESIDUAL_RMSNORM) {
      vec_t v;
      v.load(s_x + col + s * kChunk);
      const float scale = kPrologue == SCALED_HEADS ? s_scale[(col + s * kChunk) / kHeadDim] : 1.0f;
#pragma unroll
      for (uint32_t i = 0; i < kVec / 2; ++i) {
        xs[i] = cast<fp32x2_t>(v[i]);
        if constexpr (kPrologue == SCALED_HEADS) xs[i] = {xs[i].x * scale, xs[i].y * scale};
      }
    } else {
#pragma unroll
      for (uint32_t j = 0; j < 2; ++j) {
        fvec_t v;
        v.load(s_x + col + s * kChunk, j);
        xs[2 * j] = v[0];
        xs[2 * j + 1] = v[1];
      }
    }
#pragma unroll
    for (uint32_t i = 0; i < kVec / 2; ++i) {
#pragma unroll
      for (uint32_t p = 0; p < kParts; ++p) {
        const auto wf = cast<fp32x2_t>(w[p][s][i]);
        acc[p] = fmaf(wf.x, xs[i].x, acc[p]);
        acc[p] = fmaf(wf.y, xs[i].y, acc[p]);
      }
    }
  }
#pragma unroll
  for (uint32_t p = 0; p < kParts; ++p) {
    acc[p] = warp::reduce_sum(acc[p]);
    if (lane == 0) s_sum[group][p][slice] = acc[p];
  }
  __syncthreads();

  const uint32_t n = blockIdx.x * kGroups + tid;
  if (tid >= kGroups || n >= kOut) return;
  float y[kParts];
#pragma unroll
  for (uint32_t p = 0; p < kParts; ++p) {
    y[p] = s_sum[tid][p][0];
#pragma unroll
    for (uint32_t s = 1; s < kSlices; ++s)
      y[p] += s_sum[tid][p][s];
  }
  if constexpr (kPrologue == RESIDUAL_RMSNORM || kPrologue == SCALED_X) {
    float sum = s_square[0];
#pragma unroll
    for (uint32_t i = 1; i < kWarps; ++i)
      sum += s_square[i];
    const float scale = 1.0f / sqrtf(sum / static_cast<float>(K) + params.eps);
#pragma unroll
    for (uint32_t p = 0; p < kParts; ++p)
      y[p] *= scale;
  }
  if constexpr (kEpilogue == SWIGLU) {
    y[0] = activation::silu(y[0]) * y[1];
  } else if constexpr (kEpilogue == CONV1D_SILU) {
    if (n < params.conv_dim) {
      bf16_t* tail = params.conv_tail + static_cast<int64_t>(n) * 3;
      const float4 c = reinterpret_cast<const float4*>(params.conv_weight)[n];
      const bf16_t t1 = tail[1];
      const bf16_t t2 = tail[2];
      const float conv = c.x * cast<fp32_t>(tail[0]) + c.y * cast<fp32_t>(t1) + c.z * cast<fp32_t>(t2) + c.w * y[0];
      tail[0] = t1;
      tail[1] = t2;
      tail[2] = cast<bf16_t>(y[0]);
      y[0] = activation::silu(conv);
    }
  } else if constexpr (kEpilogue == RESIDUAL_NORM) {
    y[0] += params.residual_out[n];
    params.residual_out[n] = y[0];
    const float sum = warp::reduce_sum<kGroups>(y[0] * y[0]);
    if (tid == 0) params.squares_out[blockIdx.x] = sum;
    y[0] = fmaf(y[0], params.norm_weight[n], y[0]);
  }
  static_cast<TOut*>(params.out)[n] = cast<TOut>(y[0]);
}

template <
    uint32_t N,
    uint32_t K,
    uint32_t kGroups,
    uint32_t kSlices,
    GemvPrologue kPrologue,
    GemvEpilogue kEpilogue,
    bool kUsePDL,
    typename TOut = bf16_t>
struct Bf16StreamGemvKernel {
  static_assert(K % (device::stream_gemv::kChunk * kSlices) == 0, "each warp needs whole 512-byte chunks of a row");
  static_assert(K * (kPrologue == BF16_X ? 2 : 4) <= 40 * 1024, "x must fit static shared memory");
  static_assert(kEpilogue != SWIGLU || N % 2 == 0, "SWIGLU stacks gate and up rows");
  static_assert(std::is_same_v<TOut, bf16_t> || kEpilogue != RESIDUAL_NORM, "the next GEMV reads a BF16 row");
  static_assert(kPrologue != RESIDUAL_RMSNORM || kEpilogue != RESIDUAL_NORM, "both use norm_weight and residual_out");
  static_assert(kEpilogue != RESIDUAL_NORM || (N % kGroups == 0 && host::is_pow2(kGroups)), "whole row groups");

  using TensorView = tvm::ffi::TensorView;
  using OptionalTensor = tvm::ffi::Optional<TensorView>;

  static void
  run(const OptionalTensor x,
      const OptionalTensor squares,
      const OptionalTensor residual,
      const OptionalTensor norm_weight,
      const OptionalTensor residual_out,
      const TensorView w,
      const TensorView out,
      const OptionalTensor squares_out,
      const OptionalTensor conv_tail,
      const OptionalTensor conv_weight,
      double eps) {
    using namespace host;
    constexpr uint32_t kOut = kEpilogue == SWIGLU ? N / 2 : N;
    const uint32_t num_blocks = div_ceil(kOut, kGroups);
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({N, K}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(w);
    TensorMatcher({1, kOut}).with_dtype<TOut>().with_device(device).verify(out);
    const auto fp32 = [&](const OptionalTensor& t, auto&&... shape) {
      CHECK_HOST(t.has_value()) << "this prologue or epilogue needs one more FP32 tensor";
      TensorMatcher({shape...})  //
          .template with_dtype<fp32_t>()
          .with_device(device)
          .ensure_alignment(16)
          .verify(t.value());
      return static_cast<fp32_t*>(t.value().data_ptr());
    };
    auto params = StreamGemvParams{};
    params.w = static_cast<const bf16_t*>(w.data_ptr());
    params.out = out.data_ptr();
    params.eps = static_cast<float>(eps);
    if (x.has_value()) {
      TensorMatcher({1, K}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(x.value());
      params.x = static_cast<const bf16_t*>(x.value().data_ptr());
    } else {
      CHECK_HOST(kPrologue == RESIDUAL_RMSNORM) << "only the residual delta is optional";
    }
    if constexpr (kPrologue == RESIDUAL_RMSNORM) {
      params.residual = fp32(residual, 1, K);
      params.norm_weight = fp32(norm_weight, K);
      if (residual_out.has_value()) params.residual_out = fp32(residual_out, 1, K);
      CHECK_HOST(params.residual_out != params.residual) << "residual_out must not alias residual";
    } else if constexpr (kPrologue == SCALED_X) {
      auto S = SymbolicSize{"num_squares"};
      params.squares = fp32(squares, S);
      params.num_squares = static_cast<uint32_t>(S.unwrap());
    } else if constexpr (kPrologue == SCALED_HEADS) {
      params.squares = fp32(squares, K / device::stream_gemv::kHeadDim, device::stream_gemv::kHeadParts);
    }
    if constexpr (kEpilogue == RESIDUAL_NORM) {
      params.residual_out = fp32(residual_out, 1, N);
      params.norm_weight = fp32(norm_weight, N);
      params.squares_out = fp32(squares_out, num_blocks);
    }
    if constexpr (kEpilogue == CONV1D_SILU) {
      CHECK_HOST(conv_tail.has_value() && conv_weight.has_value()) << "CONV1D_SILU needs conv_tail and conv_weight";
      auto C = SymbolicSize{"conv_dim"};
      TensorMatcher({C, 3}).with_dtype<bf16_t>().with_device(device).verify(conv_tail.value());
      TensorMatcher({C, 4}).with_dtype<fp32_t>().with_device(device).ensure_alignment(16).verify(conv_weight.value());
      CHECK_HOST(C.unwrap() <= N) << C.unwrap() << " conv channels for " << N << " rows";
      params.conv_tail = static_cast<bf16_t*>(conv_tail.value().data_ptr());
      params.conv_weight = static_cast<const fp32_t*>(conv_weight.value().data_ptr());
      params.conv_dim = static_cast<uint32_t>(C.unwrap());
    }
    LaunchKernel(num_blocks, kGroups * kSlices * device::kWarpThreads, device.unwrap())
        .enable_pdl(kUsePDL)(
            bf16_stream_gemv_kernel<N, K, kGroups, kSlices, kPrologue, kEpilogue, kUsePDL, TOut>, params);
  }
};

}  // namespace sglang
