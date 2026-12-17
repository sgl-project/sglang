// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// MoE router logits for few tokens: logits[M, E] (fp32) = x[M, K] (bf16) @ w[E, K]^T (bf16) in one launch.
//
// Replaces the cuBLAS bf16 GEMM with fp32 output for decode-size batches. bf16 x bf16 products are exact; the tensor
// cores accumulate in fp32, then the partials are summed in a fixed order (warps 0..7 of a CTA, then the K slices
// 0..kSlices-1), so the result is deterministic and bitwise reproducible. Grid: (E / 32) expert tiles x (kSlices /
// kSlicesPerCta) CTAs, no thread block cluster. Each warp owns a K/(kSlices * 8) span of each of its CTA's slices and
// holds those 32 experts' weights as WMMA fragments, loaded before the PDL wait (the weights never depend on the
// previous kernel). The CTA's slices of every token row are staged in shared memory with one batch of cp.async;
// tokens run as n-tiles of 8 (m32n8k16).

#include <sgl_kernel/once.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <mma.h>

namespace sglang {

namespace device::ergo_router::ptx {

SGL_DEVICE void cp_async_commit_group() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}

SGL_DEVICE void cp_async_wait_all() {
  asm volatile("cp.async.wait_all;" ::: "memory");
}

}  // namespace device::ergo_router::ptx

inline constexpr uint32_t kRouterTileE = 32;  // WMMA m32n8k16: experts x tokens x K
inline constexpr uint32_t kRouterTileT = 8;
inline constexpr uint32_t kRouterTileK = 16;
inline constexpr uint32_t kRouterWarps = 8;

// Each K slice's partial is computed by its CTA's 8 warps (WMMA fragments, k-steps in order) and summed in warp order;
// a CTA owns kSlicesPerCta consecutive slices of one expert tile (all of their weight fragments are loaded before the
// PDL wait), stores each slice's partial in a global workspace, and the last CTA of the tile to arrive (one atomic per
// CTA) sums the kSlices partials in slice order from zero. Without a cluster the CTAs need no co-scheduled GPC slots,
// and the staging buffers are sized for kMaxTokens rows, so the grid (E / 32 * kSlices / kSlicesPerCta CTAs) fits
// beside other kernels' CTAs (SGLANG_OPT_ERGO_ROUTER_SIDE_STREAM). The arrival counters return to zero after each
// launch (CUDA-graph safe); launches sharing a workspace must not overlap.
struct ErgoRouterGemvFlatParams {
  const bf16_t* __restrict__ x;     // [M, K]
  const bf16_t* __restrict__ w;     // [E, K]
  float* __restrict__ logits;       // [M, E]
  float* __restrict__ partials;     // [E / 32, kSlices, 32, kMaxTokens]
  uint32_t* __restrict__ arrivals;  // [E / 32], zero between launches
  uint32_t num_tokens;
  uint32_t num_experts;
};

// Row stride (bf16) of the staged weight slab: 16 bytes of padding keep the WMMA row loads off one bank.
template <uint32_t kK, uint32_t kSlices, uint32_t kSlicesPerCta>
inline constexpr uint32_t kRouterFlatWStride = kK / kSlices * kSlicesPerCta + 8;

template <uint32_t kK, uint32_t kSlices, uint32_t kSlicesPerCta, uint32_t kMaxTokens, bool kStageW>
inline constexpr uint32_t kRouterFlatDynSmem =
    kMaxTokens * (kK / kSlices) * kSlicesPerCta * 2 + kRouterWarps * kRouterTileE * kMaxTokens * 4 +
    (kStageW ? kRouterTileE * kRouterFlatWStride<kK, kSlices, kSlicesPerCta> * 2 : 0);

// kStageW: the CTA's 32 x (kSlicesPerCta * K / kSlices) weight slab is copied to shared memory with 16-byte cp.async
// before the PDL wait (a few wide requests instead of the fragments' 4-byte loads), and the fragments are loaded
// from there: the same fragments, so the same logits.
// The kernel's work: true in the last CTA of an expert tile (after it wrote the tile's logits and reset its arrival
// counter), false in the others. kTriggerAfterWait: fire launch_dependents right after the PDL wait (the caller
// fires it otherwise).
template <
    uint32_t kK,
    uint32_t kSlices,
    uint32_t kSlicesPerCta,
    uint32_t kMaxTokens,
    bool kStageW,
    bool kUsePDL,
    bool kTriggerAfterWait = false>
SGL_DEVICE bool ergo_router_gemv_flat_body(const ErgoRouterGemvFlatParams& p) {
  using namespace device;
  namespace wmma = nvcuda::wmma;

  constexpr uint32_t kThreads = kRouterWarps * kWarpThreads;
  constexpr uint32_t kSliceK = kK / kSlices;
  constexpr uint32_t kCtaK = kSliceK * kSlicesPerCta;
  constexpr uint32_t kWarpK = kSliceK / kRouterWarps;
  constexpr uint32_t kKSteps = kWarpK / kRouterTileK;
  constexpr uint32_t kCtasPerTile = kSlices / kSlicesPerCta;
  constexpr uint32_t kVec = 8;  // bf16 per 16-byte cp.async
  static_assert(kK % (kSlices * kRouterWarps * kRouterTileK) == 0, "K must split into whole WMMA k-steps");
  static_assert(kSlices % kSlicesPerCta == 0);
  static_assert(kMaxTokens % kRouterTileT == 0 && kMaxTokens % 4 == 0);
  using a_frag_t = wmma::fragment<wmma::matrix_a, 32, 8, 16, __nv_bfloat16, wmma::row_major>;
  using b_frag_t = wmma::fragment<wmma::matrix_b, 32, 8, 16, __nv_bfloat16, wmma::col_major>;
  using c_frag_t = wmma::fragment<wmma::accumulator, 32, 8, 16, float>;

  extern __shared__ __align__(128) uint8_t dyn_smem[];
  auto* xs = reinterpret_cast<__nv_bfloat16*>(dyn_smem);                            // [tokens, kCtaK]
  auto* warp_part = reinterpret_cast<float*>(dyn_smem + kMaxTokens * kCtaK * 2);    // [warps][32][kMaxTokens]
  constexpr uint32_t kWStride = kRouterFlatWStride<kK, kSlices, kSlicesPerCta>;
  auto* wsm = reinterpret_cast<__nv_bfloat16*>(
      dyn_smem + kMaxTokens * kCtaK * 2 + kRouterWarps * kRouterTileE * kMaxTokens * 4);  // [32][kWStride] (kStageW)
  __shared__ uint32_t is_last;

  const uint32_t first_slice = (blockIdx.x % kCtasPerTile) * kSlicesPerCta;
  const uint32_t expert_tile = blockIdx.x / kCtasPerTile;
  const uint32_t warp = threadIdx.x / kWarpThreads;

  a_frag_t a[kSlicesPerCta][kKSteps];
  const auto* wbase =
      reinterpret_cast<const __nv_bfloat16*>(p.w) + static_cast<uint64_t>(expert_tile) * kRouterTileE * kK;
  constexpr uint32_t kCtaVecs = kCtaK / kVec;
  if constexpr (kStageW) {
    for (uint32_t i = threadIdx.x; i < kRouterTileE * kCtaVecs; i += kThreads) {
      const uint32_t r = i / kCtaVecs;
      const uint32_t c = i % kCtaVecs;
      ptx::cp_async_16B(
          ptx::to_shared(wsm + r * kWStride + c * kVec),
          wbase + static_cast<uint64_t>(r) * kK + first_slice * kSliceK + c * kVec);
    }
    ergo_router::ptx::cp_async_commit_group();
  } else {
#pragma unroll
    for (uint32_t j = 0; j < kSlicesPerCta; ++j) {
#pragma unroll
      for (uint32_t s = 0; s < kKSteps; ++s) {
        wmma::load_matrix_sync(a[j][s], wbase + (first_slice + j) * kSliceK + warp * kWarpK + s * kRouterTileK, kK);
      }
    }
  }

  PDLWaitPrimary<kUsePDL>();
  if constexpr (kTriggerAfterWait) PDLTriggerSecondary<kUsePDL>();

  const uint32_t num_tokens = p.num_tokens;
  const uint32_t num_tiles = (num_tokens + kRouterTileT - 1) / kRouterTileT;
  for (uint32_t i = threadIdx.x; i < num_tokens * kCtaVecs; i += kThreads) {
    const uint32_t m = i / kCtaVecs;
    const uint32_t c = i % kCtaVecs;
    ptx::cp_async_16B(
        ptx::to_shared(xs + static_cast<uint64_t>(i) * kVec),
        p.x + static_cast<uint64_t>(m) * kK + first_slice * kSliceK + c * kVec);
  }
  ergo_router::ptx::cp_async_commit_group();
  // Pad rows of the last n-tile: their output columns are discarded, zeros keep them finite.
  for (uint32_t i = num_tokens * kCtaVecs + threadIdx.x; i < num_tiles * kRouterTileT * kCtaVecs; i += kThreads) {
    *reinterpret_cast<uint4*>(xs + static_cast<uint64_t>(i) * kVec) = make_uint4(0, 0, 0, 0);
  }
  ergo_router::ptx::cp_async_wait_all();
  __syncthreads();
  if constexpr (kStageW) {
#pragma unroll
    for (uint32_t j = 0; j < kSlicesPerCta; ++j) {
#pragma unroll
      for (uint32_t s = 0; s < kKSteps; ++s) {
        wmma::load_matrix_sync(a[j][s], wsm + j * kSliceK + warp * kWarpK + s * kRouterTileK, kWStride);
      }
    }
  }

  const uint32_t outputs = kRouterTileE * num_tokens;
  float* tile_parts = p.partials + static_cast<uint64_t>(expert_tile) * kSlices * kRouterTileE * kMaxTokens;
  float* my_part = warp_part + warp * kRouterTileE * kMaxTokens;
#pragma unroll
  for (uint32_t j = 0; j < kSlicesPerCta; ++j) {
    for (uint32_t t = 0; t < num_tiles; ++t) {
      c_frag_t c;
      wmma::fill_fragment(c, 0.0f);
#pragma unroll
      for (uint32_t s = 0; s < kKSteps; ++s) {
        b_frag_t b;
        wmma::load_matrix_sync(
            b, xs + t * kRouterTileT * kCtaK + j * kSliceK + warp * kWarpK + s * kRouterTileK, kCtaK);
        wmma::mma_sync(c, a[j][s], b, c);
      }
      wmma::store_matrix_sync(my_part + t * kRouterTileT, c, kMaxTokens, wmma::mem_row_major);
    }
    __syncthreads();
    // This slice's partial: its 8 warps summed in warp order from zero.
    float* slice_part = tile_parts + (first_slice + j) * kRouterTileE * kMaxTokens;  // [32][kMaxTokens]
    for (uint32_t i = threadIdx.x; i < outputs; i += kThreads) {
      const uint32_t e = i / num_tokens;
      const uint32_t m = i % num_tokens;
      float s = 0.0f;
#pragma unroll
      for (uint32_t w = 0; w < kRouterWarps; ++w) {
        s += warp_part[(w * kRouterTileE + e) * kMaxTokens + m];
      }
      slice_part[e * kMaxTokens + m] = s;
    }
    if (j + 1 < kSlicesPerCta) __syncthreads();  // warp_part is reused by the next slice
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    is_last = atomicAdd(p.arrivals + expert_tile, 1u) == kCtasPerTile - 1;
  }
  __syncthreads();
  if (!is_last) return false;
  __threadfence();
  for (uint32_t i = threadIdx.x; i < outputs; i += kThreads) {
    const uint32_t e = i / num_tokens;
    const uint32_t m = i % num_tokens;
    float s = 0.0f;
#pragma unroll
    for (uint32_t r = 0; r < kSlices; ++r) {
      s += __ldcg(tile_parts + (r * kRouterTileE + e) * kMaxTokens + m);
    }
    p.logits[static_cast<uint64_t>(m) * p.num_experts + expert_tile * kRouterTileE + e] = s;
  }
  if (threadIdx.x == 0) p.arrivals[expert_tile] = 0;
  return true;
}

template <uint32_t kK, uint32_t kSlices, uint32_t kSlicesPerCta, uint32_t kMaxTokens, bool kStageW, bool kUsePDL>
__global__ __launch_bounds__(kRouterWarps * 32, 1) void ergo_router_gemv_flat_kernel(
    const ErgoRouterGemvFlatParams __grid_constant__ p) {
  ergo_router_gemv_flat_body<kK, kSlices, kSlicesPerCta, kMaxTokens, kStageW, kUsePDL>(p);
  PDLTriggerSecondary<kUsePDL>();
}

template <int64_t kK, int64_t kSlices, int64_t kSlicesPerCta, int64_t kMaxTokens, bool kStageW, bool kUsePDL>
struct ErgoRouterGemvFlatKernel {
  static constexpr auto kernel = ergo_router_gemv_flat_kernel<
      static_cast<uint32_t>(kK),
      static_cast<uint32_t>(kSlices),
      static_cast<uint32_t>(kSlicesPerCta),
      static_cast<uint32_t>(kMaxTokens),
      kStageW,
      kUsePDL>;
  static constexpr uint32_t kSmem = kRouterFlatDynSmem<
      static_cast<uint32_t>(kK),
      static_cast<uint32_t>(kSlices),
      static_cast<uint32_t>(kSlicesPerCta),
      static_cast<uint32_t>(kMaxTokens),
      kStageW>;

  // The kernel parameters of `run`'s arguments, after its checks; `device_out` gets the device.
  static ErgoRouterGemvFlatParams make_params(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView logits,
      const tvm::ffi::TensorView partials,
      const tvm::ffi::TensorView arrivals,
      DLDevice& device_out) {
    using namespace host;

    auto M = SymbolicSize{"num_tokens"};
    auto E = SymbolicSize{"num_experts"};
    auto T = SymbolicSize{"expert_tiles"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, kK})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(32)
        .verify(x);
    TensorMatcher({E, kK})  //
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(32)
        .verify(w);
    TensorMatcher({M, E})  //
        .with_dtype<fp32_t>()
        .with_device(device)
        .verify(logits);
    TensorMatcher({T, kSlices, kRouterTileE, kMaxTokens})  //
        .with_dtype<fp32_t>()
        .with_device(device)
        .verify(partials);
    TensorMatcher({T})  //
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(arrivals);
    const int64_t num_tokens = M.unwrap();
    const int64_t num_experts = E.unwrap();
    CHECK_HOST(num_tokens <= kMaxTokens) << "router GEMV takes at most " << kMaxTokens << " tokens, got " << num_tokens;
    CHECK_HOST(num_experts % kRouterTileE == 0) << "num_experts " << num_experts << " % " << kRouterTileE;
    CHECK_HOST(T.unwrap() >= num_experts / kRouterTileE) << "router GEMV workspace too small";
    device_out = device.unwrap();
    return ErgoRouterGemvFlatParams{
        .x = static_cast<const bf16_t*>(x.data_ptr()),
        .w = static_cast<const bf16_t*>(w.data_ptr()),
        .logits = static_cast<float*>(logits.data_ptr()),
        .partials = static_cast<float*>(partials.data_ptr()),
        .arrivals = static_cast<uint32_t*>(arrivals.data_ptr()),
        .num_tokens = static_cast<uint32_t>(num_tokens),
        .num_experts = static_cast<uint32_t>(num_experts),
    };
  }

  // CTAs of a launch: (E / 32) expert tiles x (kSlices / kSlicesPerCta).
  static uint32_t grid_size(const ErgoRouterGemvFlatParams& params) {
    return params.num_experts / kRouterTileE * static_cast<uint32_t>(kSlices / kSlicesPerCta);
  }

  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView logits,
      const tvm::ffi::TensorView partials,
      const tvm::ffi::TensorView arrivals) {
    using namespace host;
    DLDevice dev;
    const auto params = make_params(x, w, logits, partials, arrivals, dev);
    if (params.num_tokens == 0) return;
    init_once(dev.device_id, [] {
      CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem))
          << "router GEMV shared memory";
      return true;
    });
    LaunchKernel(grid_size(params), kRouterWarps * 32, dev, kSmem).config({.use_pdl = kUsePDL})(kernel, params);
  }
};

}  // namespace sglang
