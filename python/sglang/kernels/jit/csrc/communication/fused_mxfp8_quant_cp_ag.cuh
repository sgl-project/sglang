// Rank-major BF16 -> MXFP8 all-gather with linear scales and logical MoE routes.
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <sgl_kernel/distributed/communicator.cuh>

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace sglang {

namespace device::fused_mxfp8_cp_ag {

inline constexpr uint32_t kBlocks = 64;
inline constexpr uint32_t kThreads = 256;
inline constexpr uint32_t kWarps = kThreads / 32;
inline constexpr uint32_t kTile = 512;  // 16 BF16 per lane, 16 scales per warp

SGL_DEVICE void st_peer_16B(void* dst, uint4 v) {
  asm volatile(
      "st.relaxed.sys.global.L1::no_allocate.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(dst),
      "r"(v.x),
      "r"(v.y),
      "r"(v.z),
      "r"(v.w)
      : "memory");
}

template <uint32_t kWorld>
struct Params {
  distributed::PullWorkSpace<kWorld> ws;
  const bf16_t* __restrict__ x;
  const uint4* __restrict__ weights;
  const uint4* __restrict__ ids;
  size_t sf_offset;
  size_t weights_offset;
  size_t ids_offset;
  uint32_t rows;
  uint32_t tiles_per_row;
  uint32_t route_vecs;
  uint32_t rank;
};

SGL_DEVICE uint16_t quantize_pair(bf16x2_t v, float inv_scale) {
  float2 f = __bfloat1622float2(v);
  f.x = fmaxf(fminf(__fmul_rn(f.x, inv_scale), 448.0f), -448.0f);
  f.y = fmaxf(fminf(__fmul_rn(f.y, inv_scale), 448.0f), -448.0f);
  return __nv_cvt_float2_to_fp8x2(f, __NV_SATFINITE, __NV_E4M3);
}

SGL_DEVICE uint4 quantize(const bf16_t* x, uint32_t& sf) {
  AlignedVector<bf16x2_t, 4> v[2];
  v[0].load(x);
  v[1].load(x, 1);
  auto amax2 = __habs2(v[0][0]);
#pragma unroll
  for (int i = 1; i < 8; ++i) {
    amax2 = __hmax2(amax2, __habs2(v[i / 4][i % 4]));
  }
  const float local = fmaxf(__bfloat162float(amax2.x), __bfloat162float(amax2.y));
  const float amax = fmaxf(local, __shfl_xor_sync(0xffffffffu, local, 1));

  // Match FlashInfer's linear MXFP8 quantization (including all-NaN exponent cap at 254).
  const float normalized = __fmul_rn(amax, 1.0f / 448.0f);
  sf = min(254u, uint32_t{__nv_cvt_float_to_e8m0(normalized, __NV_SATFINITE, cudaRoundPosInf)});
  const float inv_scale = sf == 0 ? 0.0f : __uint_as_float((254u - sf) << 23);
  uint32_t words[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const auto lo = quantize_pair(v[i / 2][2 * (i % 2)], inv_scale);
    const auto hi = quantize_pair(v[i / 2][2 * (i % 2) + 1], inv_scale);
    words[i] = lo | (uint32_t{hi} << 16);
  }
  return {words[0], words[1], words[2], words[3]};
}

template <uint32_t kWorld>
__global__
__launch_bounds__(kThreads, 4) void fused_mxfp8_quant_cp_ag_kernel(const __grid_constant__ Params<kWorld> p) {
  const auto& ws = p.ws;
  auto barrier = [&] {
    distributed::Barrier<kWorld>(ws.semaphores.data(), p.rank).arrive_rel_acq();
    __syncthreads();
  };
  auto store = [&](size_t offset, uint4 v) {
#pragma unroll
    for (uint32_t step = 0; step < kWorld; ++step) {
      st_peer_16B(ws.workspaces[(p.rank + step) % kWorld] + offset, v);
    }
  };

  // Order previous consumers (including in-place ID masking) before reusing slabs.
  barrier();
  const uint32_t lane = get_lane_id();
  const uint32_t tiles = p.rows * p.tiles_per_row;
  for (uint32_t tile = blockIdx.x * kWarps + threadIdx.x / 32; tile < tiles; tile += gridDim.x * kWarps) {
    const size_t dst_tile = size_t{p.rank} * tiles + tile;
    uint32_t sf;
    store(dst_tile * kTile + lane * 16u, quantize(p.x + size_t{tile} * kTile + lane * 16u, sf));

    // Even lanes own groups 0..15; pack 16 linear UE8M0 bytes via two warp shuffles.
    const uint32_t word = sf | (__shfl_down_sync(0xffffffffu, sf, 2) << 8) |
                          (__shfl_down_sync(0xffffffffu, sf, 4) << 16) | (__shfl_down_sync(0xffffffffu, sf, 6) << 24);
    const uint4 scales = {
        word,
        __shfl_down_sync(0xffffffffu, word, 8),
        __shfl_down_sync(0xffffffffu, word, 16),
        __shfl_down_sync(0xffffffffu, word, 24)};
    if (lane == 0) store(p.sf_offset + dst_tile * 16u, scales);

    const uint32_t row = tile / p.tiles_per_row;
    if (tile == row * p.tiles_per_row && lane < 2 * p.route_vecs) {
      const bool is_weight = lane < p.route_vecs;
      const uint32_t idx = is_weight ? lane : lane - p.route_vecs;
      const uint4 v = (is_weight ? p.weights : p.ids)[row * p.route_vecs + idx];
      const size_t dst = (size_t{p.rank} * p.rows + row) * p.route_vecs + idx;
      store((is_weight ? p.weights_offset : p.ids_offset) + dst * 16u, v);
    }
  }
  __syncthreads();
  barrier();
}

}  // namespace device::fused_mxfp8_cp_ag

template <uint32_t kWorld>
struct FusedMxfp8QuantCpAgKernel {
  static_assert(kWorld == 2 || kWorld == 4 || kWorld == 8);
  using TensorView = tvm::ffi::TensorView;

  static void run(TensorView x, TensorView weights, TensorView ids, host::distributed::PullPlaneRef plane) {
    using namespace host;
    namespace d = device::fused_mxfp8_cp_ag;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    auto rows = SymbolicSize{"rows"};
    auto top_k = SymbolicSize{"top_k"};
    TensorMatcher({rows, -1}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(x);
    TensorMatcher({rows, top_k}).with_dtype<float>().with_device(device).ensure_alignment(16).verify(weights);
    TensorMatcher({rows, top_k}).with_dtype<int32_t>().with_device(device).ensure_alignment(16).verify(ids);

    const int64_t hidden = x.size(1);
    const int64_t k = top_k.unwrap();
    CHECK_HOST(hidden > 0 && hidden % d::kTile == 0 && k > 0 && k % 4 == 0 && k <= 64);
    CHECK_HOST(plane->capacity >= d::kBlocks);
    const int64_t row_bytes = hidden + hidden / 32 + 8 * k;
    const int64_t max_tokens = plane->num_bytes / row_bytes;
    CHECK_HOST(rows.unwrap() > 0 && rows.unwrap() <= max_tokens / kWorld);
    const size_t sf_offset = max_tokens * hidden;
    const size_t weights_offset = sf_offset + sf_offset / 32;
    const d::Params<kWorld> params{
        .ws = plane->template get_workspace<kWorld>(max_tokens * row_bytes),
        .x = static_cast<const bf16_t*>(x.data_ptr()),
        .weights = static_cast<const uint4*>(weights.data_ptr()),
        .ids = static_cast<const uint4*>(ids.data_ptr()),
        .sf_offset = sf_offset,
        .weights_offset = weights_offset,
        .ids_offset = weights_offset + max_tokens * k * 4,
        .rows = static_cast<uint32_t>(rows.unwrap()),
        .tiles_per_row = static_cast<uint32_t>(hidden / d::kTile),
        .route_vecs = static_cast<uint32_t>(k / 4),
        .rank = plane->rank,
    };
    LaunchKernel(d::kBlocks, d::kThreads, device.unwrap())(d::fused_mxfp8_quant_cp_ag_kernel<kWorld>, params);
  }
};

}  // namespace sglang
