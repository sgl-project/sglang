// fp8_block_gemv whose epilogue also pushes the output tile into every peer's slot of
// the CustomAllReduceV2 push plane (one-shot, this epoch), so the all-reduce that follows
// (fused_all_reduce/push all_reduce_residual_norm_prepushed) only polls, reduces and normalizes.
// The math, the bf16 rounding and `out` are fp8_block_gemv's; the pushed vectors are the
// 16B row views the 1-shot Load prologue would have loaded from `out` and pushed, so the
// reduced result is bit-identical to fp8_block_gemv + all_reduce_residual_norm.
#include <sgl_kernel/vec.cuh>

#include <sgl_kernel/distributed/communicator.cuh>
#include <sgl_kernel/distributed/ptx.cuh>

#include "fp8_block_gemv.cuh"

namespace sglang {

namespace fp8_block_gemv {

/// Push the tile's kM x 16 bf16 outputs as 2 x kM 16-byte vectors (8 output rows each)
/// to slot `rank` of every peer, at vector index token * (N / 8) + n0 / 8 + h.
template <uint32_t kM, uint32_t kWorldSize>
SGL_DEVICE void push_tile(
    const bf16_t (*s_tile)[kTileN],
    const device::distributed::PushWorkSpace<kWorldSize>& ws,
    uint32_t rank,
    uint32_t n0,
    int64_t n) {
  using Lamport = device::distributed::LamportTrait<bf16_t, 8, /*kAtom=*/4>;
  using Vec = device::AlignedVector<bf16x2_t, 4>;
  const uint32_t t = threadIdx.x;
  if (t >= 2 * kM) return;
  const uint32_t m = t / 2, h = t % 2;
  const auto epoch = device::distributed::PushEpoch<kWorldSize>{ws};
  Vec v;
  *reinterpret_cast<uint4*>(&v) = *reinterpret_cast<const uint4*>(&s_tile[m][h * 8]);
  Lamport::clear_pos_zero(v.data());
  const int64_t vid = static_cast<int64_t>(m) * (n / 8) + n0 / 8 + h;
#pragma unroll
  for (uint32_t i = 0; i < kWorldSize; ++i) {
    device::ptx::st_relaxed_16B(v, epoch.slot_ptr(/*dst=*/i, /*src=*/rank), vid);
  }
}

/// gemv_tile's epilogue that collects the tile in shared memory and pushes it.
template <uint32_t kM, uint32_t kWorldSize>
struct PushEpilogue {
  bf16_t (*tile)[kTileN];  // [kMmaN][kTileN] in shared memory: [token][row]
  const device::distributed::PushWorkSpace<kWorldSize>& ws;
  uint32_t rank;

  SGL_DEVICE void store(uint32_t token, uint32_t row, bf16_t v) const {
    tile[token][row] = v;
  }
  SGL_DEVICE void finish(uint32_t n0, int64_t n) const {
    __syncthreads();
    push_tile<kM, kWorldSize>(tile, ws, rank, n0, n);
  }
};

}  // namespace fp8_block_gemv

/// fp8_block_gemv::gemv_tile that also pushes its tile (see fp8_block_gemv::push_tile).
template <
    uint32_t kM,
    uint32_t K,
    uint32_t kNumWarps,
    uint32_t kBlocksPerWarp,
    uint32_t kSplit,
    bool kUsePDL,
    uint32_t kWorldSize>
__global__ void __launch_bounds__(kNumWarps * 32) fp8_block_gemv_push_kernel(
    bf16_t* __restrict__ out,
    const int64_t ld_out,
    const bf16_t* __restrict__ x,
    const int64_t ld_x,
    const uint8_t* __restrict__ w,
    const int32_t* __restrict__ w_sf,
    const int64_t sf_stride,
    float* __restrict__ partial,
    int32_t* __restrict__ counter,
    const __grid_constant__ device::distributed::PushWorkSpace<kWorldSize> ws,
    const uint32_t rank) {
  using namespace fp8_block_gemv;
  __shared__ __align__(16) bf16_t s_tile[kMmaN][kTileN];
  gemv_tile<kM, K, kNumWarps, kBlocksPerWarp, kSplit, kUsePDL>(
      out, ld_out, x, ld_x, w, w_sf, sf_stride, partial, counter, PushEpilogue<kM, kWorldSize>{s_tile, ws, rank});
}

/**
 * \brief Launch fp8_block_gemv_push_kernel on validated tensors: Fp8BlockGemv::run's
 * tensors, plus the communicator whose push plane takes the [kM, N] output.
 */
template <
    uint32_t kM,
    uint32_t K,
    uint32_t kNumWarps,
    uint32_t kBlocksPerWarp,
    uint32_t kSplit,
    bool kUsePDL,
    uint32_t kWorldSize>
struct Fp8BlockGemvPush {
  static void
  run(host::distributed::CommunicatorRef ref,
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView w_sf,
      const tvm::ffi::TensorView partial,
      const tvm::ffi::TensorView counter,
      const tvm::ffi::TensorView out) {
    using namespace host;
    using Gemv = Fp8BlockGemv<kM, K, kNumWarps, kBlocksPerWarp, kSplit, kUsePDL>;
    const int64_t n = Gemv::verify(x, w, w_sf, partial, counter, out);
    const auto& push = ref.get()->get_push_obj();
    CHECK_HOST(push.world_size == kWorldSize) << "communicator holds " << push.world_size << " ranks";
    CHECK_HOST(out.stride(0) == n) << "the pushed row view is [kM, N] contiguous";
    const int64_t nbytes = int64_t(kM) * n * sizeof(bf16_t);
    CHECK_HOST(nbytes <= push.slot_bytes) << nbytes << " bytes exceed the push slot";
    Gemv::launch(
        fp8_block_gemv_push_kernel<kM, K, kNumWarps, kBlocksPerWarp, kSplit, kUsePDL, kWorldSize>,
        x,
        w,
        w_sf,
        partial,
        counter,
        out,
        push.get_workspace<kWorldSize>(nbytes),
        push.rank);
  }
};

}  // namespace sglang
