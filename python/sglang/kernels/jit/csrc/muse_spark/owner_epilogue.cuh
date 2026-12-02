// Row-owned layer boundary for Muse Spark's large prefill passes: post-norm of the
// branch, gated residual add and pre-norm of the next operator, on the rows this rank
// owns only. With `reduce_branch` the branch rows are read as the sum over the ranks
// (multimem.ld_reduce on the exchange's symmetric buffer); the normalised BF16 rows are
// published to every rank with multimem.st unless `local_output`. Same row arithmetic
// as norm_residual.cuh, whose helpers it uses. Two McBarrier arrivals per launch on the
// caller's own symmetric semaphores.
#pragma once
#include <sgl_kernel/tma_utils.cuh>

#include <sgl_kernel/distributed/communicator.cuh>

#include "norm_residual.cuh"
namespace sglang {

using tvm::ffi::Optional;
struct OwnerNormParams {
  i64 row0, rows;
  bool reduce_branch, local_branch, local_output;
  device::distributed::Semaphore* sem_local;
  device::distributed::Semaphore* sem_mc;
  const void *branch, *stream;
  void *output, *new_stream, *router_out;
  const void *post_weight, *pre_weight, *alpha, *beta;
  float post_eps, pre_eps;
  int num_rows;
  bool gate_channel_wise, has_pre_weight, pre_norm_bf16;
};

template <i64 kH, int kNT, bool kUsePDL, bool kWeightPF, bool kPostScale, bool kRouter, bool kPostW, bool kGate>
SGL_DEVICE void owner_norm_row(const OwnerNormParams& params, i64 local_row) {
  using namespace device;
  using namespace device::norm_residual;

  const int kPacks = kH / (kNT * kVec), kWarps = kNT / kWarpThreads, kPreSlots = kWeightPF ? kPacks : 1;
  static_assert(kH % (kNT * kVec) == 0);

  using BF16Vec = AlignedVector<bf16x2_t, kPairs>;
  using F32Vec = AlignedVector<fp32x2_t, kFPairs>;

  const i64 base = local_row * kH, global_base = (params.row0 + local_row) * kH;
  const auto branch = static_cast<const bf16_t*>(params.branch) + (params.local_branch ? base : global_base);
  const auto stream = static_cast<const fp32_t*>(params.stream) + base;
  const auto out = static_cast<bf16_t*>(params.output) + global_base;
  const auto new_stream = static_cast<fp32_t*>(params.new_stream) + base;
  const auto router = static_cast<fp32_t*>(params.router_out) + (kRouter ? base : 0);
  const auto post_ptr = static_cast<const bf16_t*>(params.post_weight);
  const auto pre_ptr = static_cast<const bf16_t*>(params.pre_weight);
  const auto alpha_ptr = static_cast<const fp32_t*>(params.alpha);
  const auto beta_ptr = static_cast<const fp32_t*>(params.beta);

  __shared__ float smem[kWarps == 1 ? 1 : 2 * kWarps];

  const bool channel_wise = kGate && params.gate_channel_wise, has_pre = params.has_pre_weight,
             pre_bf16 = params.pre_norm_bf16;

  fp32x2_t vals[kPacks][kPairs];
  fp32x2_t post_w[kPostW ? kPacks : 1][kPairs];
  F32Vec stream_v[kPacks][kFParts];
  F32Vec alpha_pf[kPreSlots][kFParts], beta_pf[kPreSlots][kFParts];
  BF16Vec pre_w_pf[kPreSlots];

  float sum_sq = 0.0f;
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    const int idx = threadIdx.x + p * kNT;
    BF16Vec branch_v;
    if (params.reduce_branch)
      ptx::ld_multimem_16B(branch_v, branch, idx);
    else
      branch_v.load(branch, idx);
#pragma unroll
    for (int j = 0; j < kFParts; ++j)
      stream_v[p][j].load(stream, idx * kFParts + j);
    if constexpr (kWeightPF) {
      if (has_pre) pre_w_pf[p].load(pre_ptr, idx);
      if constexpr (kGate) {
        if (channel_wise) {
#pragma unroll
          for (int j = 0; j < kFParts; ++j) {
            alpha_pf[p][j].load(alpha_ptr, idx * kFParts + j);
            beta_pf[p][j].load(beta_ptr, idx * kFParts + j);
          }
        }
      }
    }
    if constexpr (kPostW) {
      BF16Vec weight_v;
      weight_v.load(post_ptr, idx);
#pragma unroll
      for (int q = 0; q < kPairs; ++q)
        post_w[p][q] = cast<fp32x2_t>(weight_v[q]);
    }
#pragma unroll
    for (int q = 0; q < kPairs; ++q) {
      auto v = cast<fp32x2_t>(branch_v[q]);
      if constexpr (kPostScale && kPostW) {
        v.x *= post_w[p][q].x;
        v.y *= post_w[p][q].y;
        v = round_bf16(v);
      }
      vals[p][q] = v;
      sum_sq = fmaf(v.x, v.x, sum_sq);
      sum_sq = fmaf(v.y, v.y, sum_sq);
    }
  }

  sum_sq = cta::reduce_sum<kNT>(sum_sq, smem);
  const float post_rstd = math::rsqrt(sum_sq / kH + params.post_eps);

  fp32x2_t gate_a = {1.0f, 1.0f};
  fp32x2_t gate_b = {1.0f, 1.0f};
  if constexpr (kGate) {
    if (!channel_wise) {
      gate_a.x = gate_a.y = *alpha_ptr;
      gate_b.x = gate_b.y = *beta_ptr;
    }
  }

  float pre_sum_sq = 0.0f;
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    const int idx = threadIdx.x + p * kNT;
    F32Vec alpha_v[kFParts], beta_v[kFParts];
    if constexpr (kGate) {
      if (channel_wise) {
#pragma unroll
        for (int j = 0; j < kFParts; ++j) {
          if constexpr (kWeightPF) {
            alpha_v[j] = alpha_pf[p][j];
            beta_v[j] = beta_pf[p][j];
          } else {
            alpha_v[j].load(alpha_ptr, idx * kFParts + j);
            beta_v[j].load(beta_ptr, idx * kFParts + j);
          }
        }
      }
    }
    F32Vec new_stream_v[kFParts];
#pragma unroll
    for (int q = 0; q < kPairs; ++q) {
      const int h = q / kFPairs, l = q % kFPairs;
      fp32x2_t normed_b = vals[p][q];
      normed_b.x *= post_rstd;
      normed_b.y *= post_rstd;
      if constexpr (!kPostScale && kPostW) {
        normed_b.x *= post_w[p][q].x;
        normed_b.y *= post_w[p][q].y;
      }
      normed_b = round_bf16(normed_b);
      const fp32x2_t s = stream_v[p][h][l];
      fp32x2_t new_s;
      if constexpr (kGate) {
        const fp32x2_t ga = channel_wise ? alpha_v[h][l] : gate_a;
        const fp32x2_t gb = channel_wise ? beta_v[h][l] : gate_b;
        new_s.x = ga.x * s.x + gb.x * normed_b.x;
        new_s.y = ga.y * s.y + gb.y * normed_b.y;
      } else {
        new_s.x = s.x + normed_b.x;
        new_s.y = s.y + normed_b.y;
      }
      new_stream_v[h][l] = new_s;
      const fp32x2_t pre_v = pre_bf16 ? round_bf16(new_s) : new_s;
      vals[p][q] = pre_v;
      pre_sum_sq = fmaf(pre_v.x, pre_v.x, pre_sum_sq);
      pre_sum_sq = fmaf(pre_v.y, pre_v.y, pre_sum_sq);
    }
#pragma unroll
    for (int j = 0; j < kFParts; ++j)
      new_stream_v[j].store(new_stream, idx * kFParts + j);
  }

  pre_sum_sq = cta::reduce_sum<kNT>(pre_sum_sq, kWarps == 1 ? smem : smem + kWarps);
  const float pre_rstd = math::rsqrt(pre_sum_sq / kH + params.pre_eps);

#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    const int idx = threadIdx.x + p * kNT;
    BF16Vec weight_v;
    if (has_pre) {
      if constexpr (kWeightPF) {
        weight_v = pre_w_pf[p];
      } else {
        weight_v.load(pre_ptr, idx);
      }
    }
    BF16Vec out_v;
    F32Vec router_v[kFParts];
#pragma unroll
    for (int q = 0; q < kPairs; ++q) {
      fp32x2_t v = vals[p][q];
      v.x *= pre_rstd;
      v.y *= pre_rstd;
      if (has_pre) {
        const auto wf = cast<fp32x2_t>(weight_v[q]);
        v.x *= wf.x;
        v.y *= wf.y;
      }
      if (pre_bf16) v = round_bf16(v);
      out_v[q] = cast<bf16x2_t>(v);
      if constexpr (kRouter) {
        router_v[q / kFPairs][q % kFPairs] = v;
      }
    }
    if (params.local_output)
      out_v.store(out, idx);
    else
      ptx::st_multimem_16B(out_v, out, idx);
    if constexpr (kRouter) {
#pragma unroll
      for (int j = 0; j < kFParts; ++j)
        router_v[j].store(router, idx * kFParts + j);
    }
  }
}

// Normalize this rank's owned rows.
template <i64 kH, int kThreads, bool kUsePDL, bool kPrefetch, bool kScale, bool kPostW, bool kGate>
__global__ void __launch_bounds__(kThreads, 1)
    owner_all_reduce_norm_kernel(const __grid_constant__ OwnerNormParams params) {
  const auto barrier = device::distributed::McBarrier(params.sem_local, params.sem_mc, 8);
  device::PDLWaitPrimary<kUsePDL>();
  barrier.arrive_relaxed();
  __syncthreads();
  for (i64 row = blockIdx.x; row < params.rows; row += gridDim.x) {
    owner_norm_row<kH, kThreads, kUsePDL, kPrefetch, kScale, false, kPostW, kGate>(params, row);
    __syncthreads();
  }
  if (params.local_output) asm volatile("fence.proxy.alias;" ::: "memory");
  device::PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  barrier.arrive_rel_acq();
}

template <i64 kH, int kThreads, bool kUsePDL, bool kPrefetch, bool kScale>
struct OwnerEpilogue {
  static void
  run(TV branch,
      TV stream,
      TV output,
      Optional<TV> post_ptr,
      Optional<TV> pre_ptr,
      Optional<TV> alpha,
      Optional<TV> beta,
      double post_eps,
      double pre_eps,
      bool pre_bf16,
      i64 row0,
      i64 rows,
      i64 branch_mc,
      i64 output_mc,
      TV semaphores,
      i64 semaphore_mc,
      i64 num_blocks,
      bool reduce_branch,
      bool local_branch,
      bool local_output) {
    using namespace host;
    SymbolicSize R = {"owned_rows"}, M = {"all_rows"}, B = {"branch_rows"}, G = {"gate_dim"};
    SymbolicDevice device;
    device.set_options<kDLCUDA>();
    SGL_CHECK_TENSOR(bf16_t, branch, device, B, kH);
    SGL_CHECK_TENSOR(fp32_t, stream, device, R, kH);
    SGL_CHECK_TENSOR(bf16_t, output, device, M, kH);
    CHECK_HOST(rows == R.unwrap() && row0 >= 0 && row0 + rows <= M.unwrap());
    CHECK_HOST(B.unwrap() >= (local_branch ? rows : row0 + rows));
    CHECK_HOST(output_mc != 0 && semaphore_mc != 0 && num_blocks > 0);
    CHECK_HOST(!reduce_branch || (branch_mc != 0 && !local_branch));
    CHECK_HOST(semaphores.numel() >= num_blocks * sizeof(device::distributed::Semaphore));
    if (post_ptr.has_value()) SGL_CHECK_TENSOR(bf16_t, post_ptr.value(), device, kH);
    if (pre_ptr.has_value()) SGL_CHECK_TENSOR(bf16_t, pre_ptr.value(), device, kH);
    const bool gate = alpha.has_value();
    CHECK_HOST(gate == beta.has_value());
    if (gate) {
      SGL_CHECK_TENSOR(fp32_t, alpha.value(), device, G);
      SGL_CHECK_TENSOR(fp32_t, beta.value(), device, G);
      CHECK_HOST(G.unwrap() == 1 || G.unwrap() == kH);
    }
    OwnerNormParams params{};
    params.row0 = row0;
    params.rows = rows;
    params.reduce_branch = reduce_branch;
    params.local_branch = local_branch;
    params.local_output = local_output;
    params.sem_local = static_cast<device::distributed::Semaphore*>(semaphores.data_ptr());
    params.sem_mc = reinterpret_cast<device::distributed::Semaphore*>(semaphore_mc);
    params.branch = reduce_branch ? ((void*)(branch_mc)) : branch.data_ptr();
    params.stream = params.new_stream = stream.data_ptr();
    params.output = local_output ? output.data_ptr() : ((void*)(output_mc));
    params.post_weight = post_ptr.has_value() ? post_ptr.value().data_ptr() : nullptr;
    params.pre_weight = pre_ptr.has_value() ? pre_ptr.value().data_ptr() : nullptr;
    params.alpha = gate ? alpha.value().data_ptr() : nullptr;
    params.beta = gate ? beta.value().data_ptr() : nullptr;
    params.post_eps = float(post_eps);
    params.pre_eps = float(pre_eps);
    params.num_rows = int(M.unwrap());
    params.gate_channel_wise = gate && G.unwrap() == kH;
    params.has_pre_weight = pre_ptr.has_value();
    params.pre_norm_bf16 = pre_bf16;
    const auto launch = [&]<bool kPostW, bool kGate>() {
      LaunchKernel(num_blocks, kThreads, output.device())
          .enable_pdl(kUsePDL)(
              owner_all_reduce_norm_kernel<kH, kThreads, kUsePDL, kPrefetch, kScale, kPostW, kGate>, params);
    };
    if (post_ptr.has_value()) {
      if (gate)
        launch.template operator()<true, true>();
      else
        launch.template operator()<true, false>();
    } else {
      if (gate)
        launch.template operator()<false, true>();
      else
        launch.template operator()<false, false>();
    }
  }
};
}  // namespace sglang
