// SPDX-License-Identifier: Apache-2.0
// Topology-adaptive PCIe P2P Push Fused AllReduce + Residual Add + RMSNorm.
//
// Supports:
//   1. 1-shot unicast Lamport push (`kIslandSize == kWorldSize`, for TP=2 and
//      single-switch PIX TP=4, or tiny-M TP=8).
//   2. Hierarchical dual-switch island Lamport push (`kIslandSize == 4` for 4+4
//      TP=8, `kIslandSize == 2` for 2+2 TP=4):
//        - Stage 1: switch-local reduce-scatter across `kIslandSize` peers (0 bytes
//          across the CPU root complex).
//        - Stage 2: single paired cross-switch exchange with `rank ^ kIslandSize`
//          carrying only `1 / kIslandSize` of the payload.
//        - Stage 3: switch-local all-gather + in-register Residual Add + RMSNorm.
//
// Uses 4-phase rotating Lamport buffers (`+0 -> -0`, system-scope `.sys` 16B PTX),
// `EpochCounter` (mod-2^32 wrap-safe), and a bounded single-wave CTA grid
// (`<= num_sms - 8`) so consecutive eager or CUDA-graph-replayed launches need
// zero cross-GPU barrier kernels.

#pragma once

#include <sgl_kernel/ffi.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/distributed/communicator.cuh>
#include <sgl_kernel/distributed/fusion.cuh>
#include <sgl_kernel/distributed/ptx.cuh>

#include <algorithm>
#include <cstdint>

namespace sglang::pcie_push_ar_fusion {

inline constexpr uint32_t kNumPhases = 4;
static_assert((kNumPhases & (kNumPhases - 1u)) == 0u);

struct PciePushFusionParams {
  std::array<uint8_t*, 8> slabs;
  device::distributed::EpochCounter* __restrict__ counter;
  const bf16_t* __restrict__ partial;
  const bf16_t* __restrict__ residual;
  bf16_t* __restrict__ residual_out;
  bf16_t* __restrict__ out;
  const bf16_t* __restrict__ norm_weight;
  uint32_t num_tokens;
  uint32_t rank;
  uint32_t phase_bytes;
  uint32_t slot_bytes;
  float eps;
};

template <uint32_t kCount>
SGL_DEVICE device::distributed::VecStorage<bf16_t>
sum_vecs_bf16(const device::distributed::VecStorage<bf16_t> (&vecs)[kCount]) {
  using Vec = device::distributed::VecStorage<bf16_t>;
  Vec out;
#pragma unroll
  for (uint32_t j = 0; j < device::distributed::kVecPairs<bf16_t>; ++j) {
    auto acc = device::cast<fp32x2_t>(vecs[0][j]);
#pragma unroll
    for (uint32_t i = 1; i < kCount; ++i) {
      acc.x = device::math::fma_f32_bf16(vecs[i][j].x, bf16_t{1.0f}, acc.x);
      acc.y = device::math::fma_f32_bf16(vecs[i][j].y, bf16_t{1.0f}, acc.y);
    }
    out[j] = device::cast<bf16x2_t>(acc);
  }
  return out;
}

SGL_DEVICE device::distributed::VecStorage<bf16_t>
sum_pair_bf16(const device::distributed::VecStorage<bf16_t>& a, const device::distributed::VecStorage<bf16_t>& b) {
  using Vec = device::distributed::VecStorage<bf16_t>;
  Vec out;
#pragma unroll
  for (uint32_t j = 0; j < device::distributed::kVecPairs<bf16_t>; ++j) {
    auto acc = device::cast<fp32x2_t>(a[j]);
    acc.x = device::math::fma_f32_bf16(b[j].x, bf16_t{1.0f}, acc.x);
    acc.y = device::math::fma_f32_bf16(b[j].y, bf16_t{1.0f}, acc.y);
    out[j] = device::cast<bf16x2_t>(acc);
  }
  return out;
}

template <uint32_t kHiddenSize, uint32_t kNumWarps>
SGL_DEVICE void apply_residual_rmsnorm(
    const device::distributed::VecStorage<bf16_t>& reduced,
    const device::distributed::VecStorage<bf16_t>& res_in,
    const device::distributed::VecStorage<bf16_t>& weight,
    bf16_t* __restrict__ residual_out,
    bf16_t* __restrict__ out,
    uint32_t vid,
    float eps,
    float (&s_warp_sum)[kNumWarps],
    bool need_pre_sync) {
  using namespace device;
  using namespace device::distributed;
  constexpr float kInvHidden = 1.0f / static_cast<float>(kHiddenSize);

  VecStorage<bf16_t> sum;
#pragma unroll
  for (uint32_t j = 0; j < kVecPairs<bf16_t>; ++j) {
    sum[j] = __hadd2(reduced[j], res_in[j]);
  }
  sum.store(assume_global(residual_out), vid);

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  bf16_square_sum(sum, acc0, acc1);
  const float warp_sum = warp::reduce_sum<kWarpThreads>(acc0 + acc1);

  if (need_pre_sync) {
    __syncthreads();
  }
  if (threadIdx.x % kWarpThreads == 0u) {
    s_warp_sum[threadIdx.x / kWarpThreads] = warp_sum;
  }
  __syncthreads();

  float row_sum = 0.0f;
#pragma unroll
  for (uint32_t w = 0; w < kNumWarps; ++w) {
    row_sum += s_warp_sum[w];
  }
  const float inv_rms = rms_factor(row_sum, kInvHidden, eps);
  const VecStorage<bf16_t> normed = bf16_norm_scale(sum, weight, inv_rms);
  normed.store(assume_global(out), vid);
}

template <uint32_t kWorldSize, uint32_t kHiddenSize, bool kUsePDL>
__global__ __launch_bounds__(kHiddenSize / 8) void pcie_push_1shot_ar_rmsnorm_kernel(
    const __grid_constant__ PciePushFusionParams p) {
  using namespace device;
  using namespace device::distributed;
  static_assert(kHiddenSize % 256 == 0 && kHiddenSize <= 8192);
  constexpr uint32_t kRowVecs = kHiddenSize / 8;
  constexpr uint32_t kNumWarps = kRowVecs / kWarpThreads;

  __shared__ alignas(16) float s_warp_sum[kNumWarps];

  const uint32_t tid = threadIdx.x;
  VecStorage<bf16_t> weight;
  weight.load(assume_global(p.norm_weight), tid);

  PDLWaitPrimary<kUsePDL>();

  const uint32_t phase = p.counter->round() & (kNumPhases - 1u);
  const uint32_t phase_off = phase * p.phase_bytes;
  uint8_t* const my_phase = p.slabs[p.rank] + phase_off;

  VecStorage<bf16_t> zero_vec;
  VecLamport<bf16_t>::fill_pos_zero(zero_vec.data());

  for (uint32_t row = blockIdx.x; row < p.num_tokens; row += gridDim.x) {
    const uint32_t vid = row * kRowVecs + tid;
    VecStorage<bf16_t> self_v;
    self_v.load(assume_global(p.partial), vid);

    VecStorage<bf16_t> send_v = self_v;
    VecLamport<bf16_t>::clear_pos_zero(send_v.data());
#pragma unroll
    for (uint32_t i = 1; i < kWorldSize; ++i) {
      const uint32_t dst = (p.rank + i) % kWorldSize;
      ptx::st_relaxed_16B(send_v, p.slabs[dst] + phase_off + p.rank * p.slot_bytes, vid);
    }

    VecStorage<bf16_t> res_in;
    res_in.load(assume_global(p.residual), vid);

    VecStorage<bf16_t> vecs[kWorldSize];
    vecs[p.rank] = self_v;
    bool pending;
    do {
      pending = false;
#pragma unroll
      for (uint32_t r = 0; r < kWorldSize; ++r) {
        if (r != p.rank) {
          ptx::ld_relaxed_16B(vecs[r], my_phase + r * p.slot_bytes, vid);
          pending |= VecLamport<bf16_t>::has_pos_zero(vecs[r].data());
        }
      }
    } while (pending);

#pragma unroll
    for (uint32_t r = 0; r < kWorldSize; ++r) {
      if (r != p.rank) {
        ptx::st_relaxed_16B(zero_vec, my_phase + r * p.slot_bytes, vid);
      }
    }

    const VecStorage<bf16_t> reduced = sum_vecs_bf16<kWorldSize>(vecs);
    apply_residual_rmsnorm<kHiddenSize, kNumWarps>(
        reduced, res_in, weight, p.residual_out, p.out, vid, p.eps, s_warp_sum, row != blockIdx.x);
  }

  PDLTriggerSecondary<kUsePDL>();

  __syncthreads();
  if (tid == 0u) {
    p.counter->commit(blockIdx.x, gridDim.x);
  }
}

template <uint32_t kWorldSize, uint32_t kIslandSize, uint32_t kHiddenSize, bool kUsePDL>
__global__ __launch_bounds__(kHiddenSize / 8) void pcie_push_island_ar_rmsnorm_kernel(
    const __grid_constant__ PciePushFusionParams p) {
  using namespace device;
  using namespace device::distributed;
  static_assert((kWorldSize == 8 && kIslandSize == 4) || (kWorldSize == 4 && kIslandSize == 2));
  static_assert(kHiddenSize % 256 == 0 && kHiddenSize <= 8192);

  constexpr uint32_t kRowVecs = kHiddenSize / 8;
  constexpr uint32_t kNumWarps = kRowVecs / kWarpThreads;
  constexpr uint32_t kSliceVecs = kRowVecs / kIslandSize;

  __shared__ alignas(16) float s_warp_sum[kNumWarps];

  const uint32_t tid = threadIdx.x;
  const uint32_t q = tid / kSliceVecs;
  const uint32_t q_off = tid % kSliceVecs;
  const uint32_t island = p.rank / kIslandSize;
  const uint32_t local = p.rank % kIslandSize;
  const uint32_t partner = p.rank ^ kIslandSize;
  const uint32_t island_base = island * kIslandSize;

  VecStorage<bf16_t> weight;
  weight.load(assume_global(p.norm_weight), tid);

  PDLWaitPrimary<kUsePDL>();

  const uint32_t phase = p.counter->round() & (kNumPhases - 1u);
  const uint32_t phase_off = phase * p.phase_bytes;
  const uint32_t qbytes = p.slot_bytes;
  uint8_t* const my_phase = p.slabs[p.rank] + phase_off;

  VecStorage<bf16_t> zero_vec;
  VecLamport<bf16_t>::fill_pos_zero(zero_vec.data());

  for (uint32_t row = blockIdx.x; row < p.num_tokens; row += gridDim.x) {
    const uint32_t vid = row * kRowVecs + tid;
    const uint32_t q_vid = row * kSliceVecs + q_off;

    VecStorage<bf16_t> self_v;
    self_v.load(assume_global(p.partial), vid);

    // Stage 1: switch-local reduce-scatter push to owner rank (island_base + q).
    if (q != local) {
      VecStorage<bf16_t> send_v = self_v;
      VecLamport<bf16_t>::clear_pos_zero(send_v.data());
      const uint32_t dst_rank = island_base + q;
      ptx::st_relaxed_16B(send_v, p.slabs[dst_rank] + phase_off + local * qbytes, q_vid);
    }

    VecStorage<bf16_t> res_in;
    res_in.load(assume_global(p.residual), vid);

    VecStorage<bf16_t> reduced;
    if (q == local) {
      VecStorage<bf16_t> island_vecs[kIslandSize];
      island_vecs[local] = self_v;
      bool pending;
      do {
        pending = false;
#pragma unroll
        for (uint32_t l = 0; l < kIslandSize; ++l) {
          if (l != local) {
            ptx::ld_relaxed_16B(island_vecs[l], my_phase + l * qbytes, q_vid);
            pending |= VecLamport<bf16_t>::has_pos_zero(island_vecs[l].data());
          }
        }
      } while (pending);

#pragma unroll
      for (uint32_t l = 0; l < kIslandSize; ++l) {
        if (l != local) {
          ptx::st_relaxed_16B(zero_vec, my_phase + l * qbytes, q_vid);
        }
      }

      const VecStorage<bf16_t> island_sum = sum_vecs_bf16<kIslandSize>(island_vecs);

      // Stage 2: single cross-switch exchange of 1/kIslandSize slice with partner rank.
      VecStorage<bf16_t> cross_send = island_sum;
      VecLamport<bf16_t>::clear_pos_zero(cross_send.data());
      ptx::st_relaxed_16B(cross_send, p.slabs[partner] + phase_off + kIslandSize * qbytes, q_vid);

      VecStorage<bf16_t> partner_sum;
      uint8_t* const my_cross = my_phase + kIslandSize * qbytes;
      do {
        ptx::ld_relaxed_16B(partner_sum, my_cross, q_vid);
      } while (VecLamport<bf16_t>::has_pos_zero(partner_sum.data()));
      ptx::st_relaxed_16B(zero_vec, my_cross, q_vid);

      reduced = (island == 0u) ? sum_pair_bf16(island_sum, partner_sum) : sum_pair_bf16(partner_sum, island_sum);

      // Stage 3: switch-local broadcast of owned slice to local island peers.
      VecStorage<bf16_t> bcast_send = reduced;
      VecLamport<bf16_t>::clear_pos_zero(bcast_send.data());
      const uint32_t stage3_off = (kIslandSize + 1u + local) * qbytes;
#pragma unroll
      for (uint32_t i = 1; i < kIslandSize; ++i) {
        const uint32_t peer_l = (local + i) % kIslandSize;
        const uint32_t dst_rank = island_base + peer_l;
        ptx::st_relaxed_16B(bcast_send, p.slabs[dst_rank] + phase_off + stage3_off, q_vid);
      }
    } else {
      uint8_t* const my_stage3 = my_phase + (kIslandSize + 1u + q) * qbytes;
      do {
        ptx::ld_relaxed_16B(reduced, my_stage3, q_vid);
      } while (VecLamport<bf16_t>::has_pos_zero(reduced.data()));
      ptx::st_relaxed_16B(zero_vec, my_stage3, q_vid);
    }

    apply_residual_rmsnorm<kHiddenSize, kNumWarps>(
        reduced, res_in, weight, p.residual_out, p.out, vid, p.eps, s_warp_sum, row != blockIdx.x);
  }

  PDLTriggerSecondary<kUsePDL>();

  __syncthreads();
  if (tid == 0u) {
    p.counter->commit(blockIdx.x, gridDim.x);
  }
}

template <uint32_t kWorldSize, uint32_t kIslandSize, uint32_t kHiddenSize, bool kUsePDL>
void launch_pcie_push_ar_rmsnorm(
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView residual_out,
    tvm::ffi::TensorView partial,
    tvm::ffi::TensorView residual,
    tvm::ffi::TensorView norm_weight,
    tvm::ffi::TensorView slab_ptrs,
    tvm::ffi::TensorView counter,
    int64_t rank,
    int64_t phase_bytes,
    int64_t slot_bytes,
    int64_t max_ctas,
    double eps) {
  using namespace host;
  auto T = SymbolicSize{"num_tokens"};
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();

  TensorMatcher({T, static_cast<int64_t>(kHiddenSize)})
      .with_dtype<bf16_t>()
      .with_device(dev)
      .ensure_alignment(16)
      .verify(partial)
      .verify(residual)
      .verify(residual_out)
      .verify(out);
  TensorMatcher({static_cast<int64_t>(kHiddenSize)})
      .with_dtype<bf16_t>()
      .with_device(dev)
      .ensure_alignment(16)
      .verify(norm_weight);
  TensorMatcher({static_cast<int64_t>(kWorldSize)}).with_dtype<int64_t>().verify(slab_ptrs);
  TensorMatcher({1}).with_dtype<int64_t>().with_device(dev).verify(counter);

  const uint32_t num_tokens = static_cast<uint32_t>(T.unwrap());
  if (num_tokens == 0u) {
    return;
  }

  std::array<uint8_t*, 8> slabs{};
  const auto* ptrs_host = static_cast<const int64_t*>(slab_ptrs.data_ptr());
  for (uint32_t r = 0; r < kWorldSize; ++r) {
    slabs[r] = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(ptrs_host[r]));
  }

  const auto params = PciePushFusionParams{
      .slabs = slabs,
      .counter = static_cast<device::distributed::EpochCounter*>(counter.data_ptr()),
      .partial = static_cast<const bf16_t*>(partial.data_ptr()),
      .residual = static_cast<const bf16_t*>(residual.data_ptr()),
      .residual_out = static_cast<bf16_t*>(residual_out.data_ptr()),
      .out = static_cast<bf16_t*>(out.data_ptr()),
      .norm_weight = static_cast<const bf16_t*>(norm_weight.data_ptr()),
      .num_tokens = num_tokens,
      .rank = static_cast<uint32_t>(rank),
      .phase_bytes = static_cast<uint32_t>(phase_bytes),
      .slot_bytes = static_cast<uint32_t>(slot_bytes),
      .eps = static_cast<float>(eps),
  };

  const uint32_t grid_ctas = std::min<uint32_t>(num_tokens, static_cast<uint32_t>(max_ctas));
  constexpr uint32_t kThreads = kHiddenSize / 8;

  if constexpr (kIslandSize == kWorldSize) {
    LaunchKernel(grid_ctas, kThreads, dev.unwrap())
        .enable_pdl(kUsePDL)(pcie_push_1shot_ar_rmsnorm_kernel<kWorldSize, kHiddenSize, kUsePDL>, params);
  } else {
    LaunchKernel(grid_ctas, kThreads, dev.unwrap())
        .enable_pdl(kUsePDL)(pcie_push_island_ar_rmsnorm_kernel<kWorldSize, kIslandSize, kHiddenSize, kUsePDL>, params);
  }
}

}  // namespace sglang::pcie_push_ar_fusion
