// MoE router logits and routes in one launch (SGLANG_OPT_ERGO_ROUTER_ROUTE_FUSED): the router GEMV of
// ergo_router_gemv.cuh, then the last CTA to finish an expert tile's logits routes every token with route_warp.cuh's
// per-token routine (one warp a token). The same logits (written as before) and the same routes as the two launches,
// bit for bit; what goes away is the route kernel's launch, its wait for the GEMV grid and its reload of the logits.
//
// The expert tiles' last CTAs count in on a second arrival counter after a fence; the last of them reads every tile's
// logits and routes the tokens in its shared memory (the GEMV's staging buffers are dead by then), then resets the
// counter (CUDA-graph safe). Launches sharing the counters must not overlap, as for the GEMV alone.

#include "ergo_router_gemv.cuh"
#include "route_warp.cuh"

namespace sglang {

struct ErgoRouterRouteParams {
  ErgoRouterGemvFlatParams gemv;
  moe::route_warp::Params route;
  uint32_t* __restrict__ route_arrivals;  // [1], zero between launches
};

// Shared memory the routing needs: s_val and s_key rows of kRouterWarps warps.
template <uint32_t E>
inline constexpr uint32_t kRouterRouteSmem = 2 * kRouterWarps * moe::route_warp::kWarpRowWords<E> * 4;

template <
    uint32_t kK,
    uint32_t kSlices,
    uint32_t kSlicesPerCta,
    uint32_t kMaxTokens,
    bool kStageW,
    uint32_t E,
    uint32_t K,
    uint32_t G,
    uint32_t TG,
    moe::route_warp::Scoring kScoring,
    typename TB,
    bool kBias,
    bool kUsePDL,
    bool kTokenBias,
    bool kTriggerAfterWait>
__global__ __launch_bounds__(kRouterWarps * 32, 1) void ergo_router_route_kernel(
    const ErgoRouterRouteParams __grid_constant__ p) {
  namespace rw = moe::route_warp;
  static_assert(E % kRouterTileE == 0);
  __shared__ uint32_t route_last;
  // kTriggerAfterWait (SGLANG_OPT_ERGO_MEGA_MOE_PRE_DISPATCH_OVERLAP): every CTA fires launch_dependents right after
  // its PDL wait, as the route kernel does after its own wait, so the pre-dispatch's x quantization runs beside the
  // GEMV and the routing; its griddepcontrol.wait still waits for this whole grid before it reads the routes.
  const bool tile_last =
      ergo_router_gemv_flat_body<kK, kSlices, kSlicesPerCta, kMaxTokens, kStageW, kUsePDL, kTriggerAfterWait>(p.gemv);
  if (tile_last) {
    // This tile's logits (every thread wrote some) visible device-wide before the tile counts in.
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
      route_last = atomicAdd(p.route_arrivals, 1u) == p.gemv.num_experts / kRouterTileE - 1;
    }
    __syncthreads();
    if (route_last) {
      __threadfence();
      extern __shared__ __align__(128) uint8_t dyn_smem[];
      constexpr uint32_t kWords = rw::kWarpRowWords<E>;
      auto* s_val = reinterpret_cast<float*>(dyn_smem);
      auto* s_key = reinterpret_cast<uint32_t*>(dyn_smem) + kRouterWarps * kWords;
      const uint32_t warp = threadIdx.x / device::kWarpThreads;
      const uint32_t lane = threadIdx.x % device::kWarpThreads;
      for (uint32_t token = warp; token < p.route.num_tokens; token += kRouterWarps) {
        rw::route_token<E, K, G, TG, kScoring, float, TB, kBias, false>(
            p.route, token, lane, rw::token_bias<TB, kTokenBias>(p.route, token), s_val + warp * kWords,
            s_key + warp * kWords);
        __syncwarp();
      }
      if (threadIdx.x == 0) *p.route_arrivals = 0;
    }
  }
  if constexpr (!kTriggerAfterWait) PDLTriggerSecondary<kUsePDL>();
}

template <
    int64_t kK,
    int64_t kSlices,
    int64_t kSlicesPerCta,
    int64_t kMaxTokens,
    bool kStageW,
    uint32_t E,
    uint32_t K,
    uint32_t G,
    uint32_t TG,
    moe::route_warp::Scoring kScoring,
    typename TB,
    bool kBias,
    bool kUsePDL,
    bool kTokenBias,
    bool kTriggerAfterWait>
struct ErgoRouterRouteKernel {
  using Gemv = ErgoRouterGemvFlatKernel<kK, kSlices, kSlicesPerCta, kMaxTokens, kStageW, kUsePDL>;
  using Route = moe::route_warp::
      RouteWarpKernel<E, K, G, TG, kScoring, float, TB, kBias, kUsePDL, false, kTokenBias, kTriggerAfterWait>;
  static constexpr auto kernel = ergo_router_route_kernel<
      static_cast<uint32_t>(kK),
      static_cast<uint32_t>(kSlices),
      static_cast<uint32_t>(kSlicesPerCta),
      static_cast<uint32_t>(kMaxTokens),
      kStageW,
      E,
      K,
      G,
      TG,
      kScoring,
      TB,
      kBias,
      kUsePDL,
      kTokenBias,
      kTriggerAfterWait>;
  static constexpr uint32_t kSmem = std::max(Gemv::kSmem, kRouterRouteSmem<E>);

  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView logits,
      const tvm::ffi::TensorView partials,
      const tvm::ffi::TensorView arrivals,
      const tvm::ffi::TensorView route_arrivals,
      const tvm::ffi::Optional<tvm::ffi::TensorView> bias,
      const tvm::ffi::TensorView out_w,
      const tvm::ffi::TensorView out_i,
      const tvm::ffi::Optional<tvm::ffi::TensorView> out_packed,
      const tvm::ffi::Optional<tvm::ffi::TensorView> num_non_padded,
      const int32_t num_shared,
      const float scale,
      const float renorm_eps,
      const bool renormalize,
      const bool apply_scale,
      const tvm::ffi::Optional<tvm::ffi::TensorView> input_ids,
      const tvm::ffi::Optional<tvm::ffi::TensorView> bias_alt,
      const int32_t bias_alt_token_id,
      const tvm::ffi::Optional<tvm::ffi::TensorView> dp_real_rows) {
    using namespace host;
    DLDevice dev, route_dev;
    ErgoRouterRouteParams params{};
    params.gemv = Gemv::make_params(x, w, logits, partials, arrivals, dev);
    params.route = Route::make_params(
        logits,
        bias,
        out_w,
        out_i,
        out_packed,
        num_non_padded,
        num_shared,
        scale,
        renorm_eps,
        renormalize,
        apply_scale,
        1.0f,
        tvm::ffi::Optional<tvm::ffi::TensorView>{},
        input_ids,
        bias_alt,
        bias_alt_token_id,
        dp_real_rows,
        route_dev);
    CHECK_HOST(params.gemv.num_experts == E) << "router + route: " << params.gemv.num_experts << " experts, built for "
                                             << E;
    auto counter_device = SymbolicDevice{};
    counter_device.set_options<kDLCUDA>();
    TensorMatcher({1})  //
        .with_dtype<int32_t>()
        .with_device(counter_device)
        .verify(route_arrivals);
    params.route_arrivals = static_cast<uint32_t*>(route_arrivals.data_ptr());
    if (params.gemv.num_tokens == 0) return;
    init_once(dev.device_id, [] {
      CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem))
          << "router + route shared memory";
      return true;
    });
    LaunchKernel(Gemv::grid_size(params.gemv), kRouterWarps * 32, dev, kSmem)
        .config({.use_pdl = kUsePDL})(kernel, params);
  }
};

}  // namespace sglang
