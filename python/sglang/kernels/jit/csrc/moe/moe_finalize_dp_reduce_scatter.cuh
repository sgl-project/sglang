// Decode M384 / H6144 / top-k 8 MXFP8 over the GLM attention-DP push plane.
#include <sgl_kernel/math.cuh>

#include "../kimi_k3/comm/sp_collective.cuh"

namespace sglang::mxfp8_dp_finalize {

constexpr uint32_t kWorld = 8;
constexpr uint32_t kHidden = 6144;
constexpr uint32_t kTopK = 8;
constexpr uint32_t kLanes = 8;
using Vec = device::AlignedVector<bf16x2_t, kLanes / 2>;

struct Inputs {
  const bf16_t* rows;
  const int32_t* indices;
  const float* weights;
  const bf16_t* shared;
  uint32_t row_stride;
};

SGL_DEVICE Vec finalize_vec(const Inputs& p, uint32_t vid) {
  constexpr uint32_t kVecsPerRow = kHidden / kLanes;
  const auto token = vid / kVecsPerRow;
  const auto col = vid % kVecsPerRow;
  const auto lane = threadIdx.x % 32;
  int32_t row = -1;
  float w = 0;
  if (lane < kTopK) {
    row = p.indices[token * kTopK + lane];
    w = p.weights[token * kTopK + lane];
  }
  Vec shared;
  shared.load(p.shared, vid);
  fp32x2_t acc[kLanes / 2]{};
  // Lanes in a warp belong to one token. Walk its local experts in original
  // slot order, retaining the FP32 weight and the FI finalize FMA order.
  uint32_t active = __ballot_sync(0xffffffff, row >= 0);
  while (active) {
    const auto slot = __ffs(active) - 1;
    active &= active - 1;
    const auto src = __shfl_sync(0xffffffff, row, slot);
    const auto weight = __shfl_sync(0xffffffff, w, slot);
    Vec x;
    x.load(p.rows + uint32_t(src) * p.row_stride, col);
#pragma unroll
    for (uint32_t i = 0; i < kLanes / 2; ++i) {
      acc[i] = device::math::fma_f32x2({weight, weight}, device::cast<fp32x2_t>(x[i]), acc[i]);
    }
  }
  Vec out;
#pragma unroll
  for (uint32_t i = 0; i < kLanes / 2; ++i) {
    // Ordinary FI rounds the routed result to BF16 before the sharded
    // shared-expert add, which rounds again before the cross-rank sum.
    const auto routed = device::cast<fp32x2_t>(device::cast<bf16x2_t>(acc[i]));
    const auto sh = device::cast<fp32x2_t>(shared[i]);
    out[i] = device::cast<bf16x2_t>(fp32x2_t{routed.x + sh.x, routed.y + sh.y});
  }
  return out;
}

__global__ void
finalize_reduce_scatter_kernel(const __grid_constant__ Inputs p, const __grid_constant__ sp_collective::Params c) {
  // Both FC2 and the shared-expert stream join must be visible before reading.
  device::PDLWaitPrimary<true>();
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t stride = gridDim.x * blockDim.x;
  const auto phase_offset = c.counter->load() * kWorld * c.stride_bytes;
  const auto producer_offset = phase_offset + c.rank * c.stride_bytes;
  for (uint32_t vid = tid; vid < kWorld * c.local_vecs; vid += stride) {
    auto x = finalize_vec(p, vid);
    sp_collective::Lamport::clear_pos_zero(x.data());
    const auto owner = vid / c.local_vecs;
    device::ptx::st_relaxed_16B(x, c.push_workspaces[owner] + producer_offset, vid % c.local_vecs);
  }
  device::PDLTriggerSecondary<true>();
  sp_collective::poll_reduce_and_commit<kWorld, false>(c, phase_offset, tid, stride);
}

inline void
run(CommunicatorRef ref,
    tvm::ffi::TensorView rows,
    tvm::ffi::TensorView indices,
    tvm::ffi::TensorView weights,
    tvm::ffi::TensorView shared,
    tvm::ffi::TensorView output) {
  using namespace host;
  constexpr uint32_t kTokens = 384, kThreads = 256;
  using SP = SPCollectiveKernel<kWorld, true>;
  auto c = SP::make_params(*ref.get(), shared, output, std::nullopt, false);
  SP::bind_push(c, ref.get()->get_push_obj());
  auto dev = SymbolicDevice{};
  dev.set_options<kDLGPU>();
  TensorMatcher({kTokens * kHidden}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(16).verify(shared);
  TensorMatcher({kTokens * kHidden / kWorld}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(16).verify(output);
  TensorMatcher({kTokens * kTopK}).with_dtype<int32_t>().with_device(dev).verify(indices);
  TensorMatcher({kTokens, kTopK}).with_dtype<float>().with_device(dev).verify(weights);
  TensorMatcher({-1, kHidden})
      .with_strides({-1, 1})
      .with_dtype<bf16_t>()
      .with_device(dev)
      .ensure_alignment(16)
      .verify(rows);
  CHECK_HOST(
      rows.stride(0) >= kHidden && rows.stride(0) % kLanes == 0 &&
      rows.size(0) * rows.stride(0) <= int64_t{UINT32_MAX});
  const auto p = Inputs{
      static_cast<const bf16_t*>(rows.data_ptr()),
      static_cast<const int32_t*>(indices.data_ptr()),
      static_cast<const float*>(weights.data_ptr()),
      static_cast<const bf16_t*>(shared.data_ptr()),
      static_cast<uint32_t>(rows.stride(0))};
  // All polling CTAs must be resident so that every owner receives every push.
  const auto dev_id = shared.device().device_id;
  const auto resident =
      runtime::get_blocks_per_sm(finalize_reduce_scatter_kernel, kThreads) * runtime::get_sm_count(dev_id);
  LaunchKernel(std::min(512u, static_cast<uint32_t>(resident)), kThreads, shared.device())
      .enable_pdl(true)(finalize_reduce_scatter_kernel, p, c);
}

}  // namespace sglang::mxfp8_dp_finalize
