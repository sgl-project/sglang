// MoE router logits for few tokens: logits[M, E] (fp32) = x[M, K] (bf16) @ w[E, K]^T (bf16) in one launch.
//
// Replaces x.float(), the cuBLAS TF32 split-K GEMM and its separate splitKreduce kernel. bf16 x bf16 products are
// exact; the tensor cores accumulate in fp32, then the partials are summed in a fixed order (warps 0..7 of a CTA,
// then cluster ranks 0..kClusterK-1 over DSMEM), so the result is deterministic and bitwise reproducible.
// Grid: (E / 32) expert tiles x kClusterK K slices, one cluster per expert tile. Each warp owns a K/(kClusterK * 8)
// span of its CTA's slice and holds those 32 experts' weights as WMMA fragments, loaded before the PDL wait (the
// weights never depend on the previous kernel). The slice of every token row is staged in shared memory with one
// batch of cp.async; tokens run as n-tiles of 8 (m32n8k16).

#include <sgl_kernel/once.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cooperative_groups.h>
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

struct ErgoRouterGemvParams {
  const bf16_t* __restrict__ x;  // [M, K]
  const bf16_t* __restrict__ w;  // [E, K]
  float* __restrict__ logits;    // [M, E]
  uint32_t num_tokens;
  uint32_t num_experts;
};

inline constexpr uint32_t kRouterTileE = 32;  // WMMA m32n8k16: experts x tokens x K
inline constexpr uint32_t kRouterTileT = 8;
inline constexpr uint32_t kRouterTileK = 16;
inline constexpr uint32_t kRouterWarps = 8;

// The staged x slice [kMaxTokens, slice] bf16, then the per-warp partials [warps, 32, kMaxTokens] fp32.
template <uint32_t kK, uint32_t kClusterK, uint32_t kMaxTokens>
inline constexpr uint32_t kRouterDynSmem =
    kMaxTokens * (kK / kClusterK) * 2 + kRouterWarps * kRouterTileE * kMaxTokens * 4;

template <uint32_t kK, uint32_t kClusterK, uint32_t kMaxTokens, bool kUsePDL>
__global__
__launch_bounds__(kRouterWarps * 32, 1) void ergo_router_gemv_kernel(const ErgoRouterGemvParams __grid_constant__ p) {
  using namespace device;
  namespace cg = cooperative_groups;
  namespace wmma = nvcuda::wmma;

  constexpr uint32_t kThreads = kRouterWarps * kWarpThreads;
  constexpr uint32_t kSliceK = kK / kClusterK;
  constexpr uint32_t kWarpK = kSliceK / kRouterWarps;
  constexpr uint32_t kKSteps = kWarpK / kRouterTileK;
  constexpr uint32_t kVec = 8;  // bf16 per 16-byte cp.async
  static_assert(kK % (kClusterK * kRouterWarps * kRouterTileK) == 0, "K must split into whole WMMA k-steps");
  static_assert(kMaxTokens % kRouterTileT == 0 && kMaxTokens % 4 == 0);
  using a_frag_t = wmma::fragment<wmma::matrix_a, 32, 8, 16, __nv_bfloat16, wmma::row_major>;
  using b_frag_t = wmma::fragment<wmma::matrix_b, 32, 8, 16, __nv_bfloat16, wmma::col_major>;
  using c_frag_t = wmma::fragment<wmma::accumulator, 32, 8, 16, float>;

  extern __shared__ __align__(128) uint8_t dyn_smem[];
  auto* xs = reinterpret_cast<__nv_bfloat16*>(dyn_smem);                            // [tokens, kSliceK]
  auto* warp_part = reinterpret_cast<float*>(dyn_smem + kMaxTokens * kSliceK * 2);  // [warps][32][kMaxTokens]
  __shared__ float cta_part[kRouterTileE * kMaxTokens];                             // [32][kMaxTokens]

  cg::cluster_group cluster = cg::this_cluster();
  const uint32_t slice = cluster.block_rank();
  const uint32_t expert_tile = blockIdx.x / kClusterK;
  const uint32_t warp = threadIdx.x / kWarpThreads;
  const uint32_t k0 = slice * kSliceK + warp * kWarpK;  // this warp's first K column

  a_frag_t a[kKSteps];
  const auto* wbase =
      reinterpret_cast<const __nv_bfloat16*>(p.w) + static_cast<uint64_t>(expert_tile) * kRouterTileE * kK;
#pragma unroll
  for (uint32_t s = 0; s < kKSteps; ++s) {
    wmma::load_matrix_sync(a[s], wbase + k0 + s * kRouterTileK, kK);
  }

  PDLWaitPrimary<kUsePDL>();

  const uint32_t num_tokens = p.num_tokens;
  const uint32_t num_tiles = (num_tokens + kRouterTileT - 1) / kRouterTileT;
  constexpr uint32_t kSliceVecs = kSliceK / kVec;
  for (uint32_t i = threadIdx.x; i < num_tokens * kSliceVecs; i += kThreads) {
    const uint32_t m = i / kSliceVecs;
    const uint32_t c = i % kSliceVecs;
    ptx::cp_async_16B(
        ptx::to_shared(xs + static_cast<uint64_t>(i) * kVec),
        p.x + static_cast<uint64_t>(m) * kK + slice * kSliceK + c * kVec);
  }
  ergo_router::ptx::cp_async_commit_group();
  // Pad rows of the last n-tile: their output columns are discarded, zeros keep them finite.
  for (uint32_t i = num_tokens * kSliceVecs + threadIdx.x; i < num_tiles * kRouterTileT * kSliceVecs; i += kThreads) {
    *reinterpret_cast<uint4*>(xs + static_cast<uint64_t>(i) * kVec) = make_uint4(0, 0, 0, 0);
  }
  ergo_router::ptx::cp_async_wait_all();
  __syncthreads();

  float* my_part = warp_part + warp * kRouterTileE * kMaxTokens;
  for (uint32_t t = 0; t < num_tiles; ++t) {
    c_frag_t c;
    wmma::fill_fragment(c, 0.0f);
#pragma unroll
    for (uint32_t s = 0; s < kKSteps; ++s) {
      b_frag_t b;
      wmma::load_matrix_sync(b, xs + t * kRouterTileT * kSliceK + warp * kWarpK + s * kRouterTileK, kSliceK);
      wmma::mma_sync(c, a[s], b, c);
    }
    wmma::store_matrix_sync(my_part + t * kRouterTileT, c, kMaxTokens, wmma::mem_row_major);
  }
  __syncthreads();

  const uint32_t outputs = kRouterTileE * num_tokens;
  for (uint32_t i = threadIdx.x; i < outputs; i += kThreads) {
    const uint32_t e = i / num_tokens;
    const uint32_t m = i % num_tokens;
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < kRouterWarps; ++w) {
      s += warp_part[(w * kRouterTileE + e) * kMaxTokens + m];
    }
    cta_part[e * kMaxTokens + m] = s;
  }
  cluster.sync();
  // Rank r writes outputs r * 256 + tid, ...: each output sums the cluster's K slices in rank order.
  for (uint32_t i = slice * kThreads + threadIdx.x; i < outputs; i += kThreads * kClusterK) {
    const uint32_t e = i / num_tokens;
    const uint32_t m = i % num_tokens;
    float s = 0.0f;
#pragma unroll
    for (uint32_t r = 0; r < kClusterK; ++r) {
      s += *cluster.map_shared_rank(&cta_part[e * kMaxTokens + m], r);
    }
    p.logits[static_cast<uint64_t>(m) * p.num_experts + expert_tile * kRouterTileE + e] = s;
  }
  PDLTriggerSecondary<kUsePDL>();
  // Keep this CTA's shared memory alive until every rank has read it.
  cluster.sync();
}

template <int64_t kK, int64_t kClusterK, int64_t kMaxTokens, bool kUsePDL>
struct ErgoRouterGemvKernel {
  static constexpr auto kernel = ergo_router_gemv_kernel<
      static_cast<uint32_t>(kK),
      static_cast<uint32_t>(kClusterK),
      static_cast<uint32_t>(kMaxTokens),
      kUsePDL>;
  static constexpr uint32_t kSmem =
      kRouterDynSmem<static_cast<uint32_t>(kK), static_cast<uint32_t>(kClusterK), static_cast<uint32_t>(kMaxTokens)>;

  static void run(const tvm::ffi::TensorView x, const tvm::ffi::TensorView w, const tvm::ffi::TensorView logits) {
    using namespace host;

    auto M = SymbolicSize{"num_tokens"};
    auto E = SymbolicSize{"num_experts"};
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
    const int64_t num_tokens = M.unwrap();
    const int64_t num_experts = E.unwrap();
    CHECK_HOST(num_tokens <= kMaxTokens) << "router GEMV takes at most " << kMaxTokens << " tokens, got " << num_tokens;
    CHECK_HOST(num_experts % kRouterTileE == 0) << "num_experts " << num_experts << " % " << kRouterTileE;
    if (num_tokens == 0) return;

    const DLDevice dev = device.unwrap();
    init_once(dev.device_id, [] {
      CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem))
          << "router GEMV shared memory";
      if constexpr (kClusterK > 8) {
        CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1))
            << "router GEMV cluster size";
      }
      return true;
    });
    const auto params = ErgoRouterGemvParams{
        .x = static_cast<const bf16_t*>(x.data_ptr()),
        .w = static_cast<const bf16_t*>(w.data_ptr()),
        .logits = static_cast<float*>(logits.data_ptr()),
        .num_tokens = static_cast<uint32_t>(num_tokens),
        .num_experts = static_cast<uint32_t>(num_experts),
    };
    const dim3 grid(static_cast<uint32_t>(num_experts / kRouterTileE * kClusterK));
    LaunchKernel(grid, kRouterWarps * 32, dev, kSmem)
        .config({.use_pdl = kUsePDL, .cluster_dim = dim3(static_cast<uint32_t>(kClusterK), 1, 1)})(kernel, params);
  }
};

}  // namespace sglang
