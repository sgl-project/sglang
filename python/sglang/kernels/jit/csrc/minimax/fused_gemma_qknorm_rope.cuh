#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

// Up to this many norm "groups" are fused into one launch. A group is a
// contiguous run of heads (within the per-token row) that share one norm
// weight and all receive RoPE. Heads not covered by any group (e.g. the V /
// index-V regions) are simply never assigned a job and left untouched.
//
// For MiniMax-M3 the groups are, in order: Q (main), K (main), index-Q,
// index-K -- which is why 4 slots are enough. This mirrors the multi-branch
// single-launch design of fused_store_kv_index.cuh (one kernel handles main
// K/V + index K/V), here applied to GemmaRMSNorm + partial RoPE.
constexpr int kMaxGroups = 4;

struct FusedGemmaQKNormParams {
  bf16_t* __restrict__ qkv;
  const bf16_t* __restrict__ weight[kMaxGroups];  // per-group norm weight [head_dim]
  uint32_t group_offset[kMaxGroups];              // head offset of the group in the row
  uint32_t group_count[kMaxGroups];               // number of heads in the group
  uint32_t num_groups;
  uint32_t total_heads;  // sum of group_count[0..num_groups)
  // Non-null for a group that also writes its output as fp8_e4m3,
  // dense [T, count, head_dim]; only the Q groups use it.
  fp8_e4m3_t* __restrict__ fp8_out[kMaxGroups];
  int64_t fp8_token_stride[kMaxGroups];
  const float* __restrict__ cos_sin_cache;
  const void* __restrict__ positions;  // dtype depends on PosT template
  uint32_t num_tokens;
  int64_t token_stride;
  float eps;
};

template <typename PosT, int64_t kHeadDim, int64_t kRopeDim, bool kUsePDL>
struct FusedTrait {
  static_assert(kHeadDim == 128 && kRopeDim == 64, "kernel specialized for HEAD_DIM=128, ROTARY_DIM=64");
  static constexpr uint32_t kWorkerSize = device::kWarpThreads;  // full warp per head
  SGL_DEVICE static void forward(const FusedGemmaQKNormParams& params) {
    using namespace device;
    const auto tx = threadIdx.x;
    const auto bx = blockIdx.x;
    const auto lane_id = tx % kWorkerSize;
    const auto work_id = (bx * blockDim.x + tx) / kWorkerSize;
    const auto total_heads = params.total_heads;
    if (work_id >= params.num_tokens * total_heads) return;
    const auto token_id = work_id / total_heads;
    const auto grouped_head = work_id % total_heads;

    // Resolve which group this job belongs to (num_groups <= kMaxGroups, so a
    // short scan is cheaper than any precomputed table and warp-uniform).
    uint32_t g = 0, base = 0;
    for (uint32_t i = 0; i < params.num_groups; ++i) {
      const auto cnt = params.group_count[i];
      if (grouped_head < base + cnt) {
        g = i;
        break;
      }
      base += cnt;
    }
    const auto local_head = grouped_head - base;
    const auto head_id = params.group_offset[g] + local_head;
    const auto weight = params.weight[g];
    const auto input = params.qkv + token_id * params.token_stride + head_id * kHeadDim;

    // prefetch weight and rope index
    const auto idx_0 = lane_id + 0;   // rope first half  [0,32)
    const auto idx_1 = lane_id + 32;  // rope second half [32, 64)
    const auto idx_2 = lane_id + 64;  // pass
    const auto idx_3 = lane_id + 96;  // pass
    const auto w0_bf16 = weight[idx_0];
    const auto w1_bf16 = weight[idx_1];
    const auto w2_bf16 = weight[idx_2];
    const auto w3_bf16 = weight[idx_3];
    const auto rope_idx = static_cast<const PosT*>(params.positions)[token_id];
    PDLWaitPrimary<kUsePDL>();

    // load input and compute RMS, fp32 accumulation for stability
    const auto i0_bf16 = input[idx_0];
    const auto i1_bf16 = input[idx_1];
    const auto i2_bf16 = input[idx_2];
    const auto i3_bf16 = input[idx_3];
    const auto [i0, i1] = cast<fp32x2_t>(bf16x2_t{i0_bf16, i1_bf16});
    const auto [i2, i3] = cast<fp32x2_t>(bf16x2_t{i2_bf16, i3_bf16});
    const auto ss = warp::reduce_sum(i0 * i0 + i1 * i1 + i2 * i2 + i3 * i3);
    const auto inv_rms = rsqrtf(ss / static_cast<float>(kHeadDim) + params.eps);

    // apply norm
    const auto [w0, w1] = cast<fp32x2_t>(bf16x2_t{w0_bf16, w1_bf16});
    const auto [w2, w3] = cast<fp32x2_t>(bf16x2_t{w2_bf16, w3_bf16});
    const auto n0 = i0 * inv_rms * (1.0f + w0);
    const auto n1 = i1 * inv_rms * (1.0f + w1);
    const auto n2 = i2 * inv_rms * (1.0f + w2);
    const auto n3 = i3 * inv_rms * (1.0f + w3);

    const auto cs = params.cos_sin_cache + rope_idx * kRopeDim;
    const auto cos = cs[lane_id];
    const auto sin = cs[lane_id + kRopeDim / 2];

    // apply rope to the first kRopeDim dims, and write back
    device::PDLTriggerSecondary<kUsePDL>();
    const auto o0 = n0 * cos - n1 * sin;
    const auto o1 = n1 * cos + n0 * sin;
    const auto [o0_bf16, o1_bf16] = cast<bf16x2_t>(fp32x2_t{o0, o1});
    const auto [o2_bf16, o3_bf16] = cast<bf16x2_t>(fp32x2_t{n2, n3});
    input[idx_0] = o0_bf16;
    input[idx_1] = o1_bf16;
    input[idx_2] = o2_bf16;
    input[idx_3] = o3_bf16;

    // The FP8 value must equal `bf16_result.to(float8_e4m3fn)`, so it is cast
    // from the rounded BF16 and not from the fp32 accumulator.
    const auto fp8 = params.fp8_out[g];
    if (fp8 != nullptr) {
      const auto out = fp8 + token_id * params.fp8_token_stride[g] + local_head * kHeadDim;
      out[idx_0] = cast<fp8_e4m3_t>(o0_bf16);
      out[idx_1] = cast<fp8_e4m3_t>(o1_bf16);
      out[idx_2] = cast<fp8_e4m3_t>(o2_bf16);
      out[idx_3] = cast<fp8_e4m3_t>(o3_bf16);
    }
  }
};

template <typename Trait>
__global__ void fused_gemma_qknorm_rope_kernel(const __grid_constant__ FusedGemmaQKNormParams params) {
  return Trait::forward(params);
}

// Multi-group fused GemmaRMSNorm + partial NeoX RoPE, in place over `qkv`.
//
// Up to kMaxGroups norm groups are passed as (weight, head offset, head count)
// triples. `w0..w3` are the per-group norm weights ([head_dim] bf16 each); the
// `offN` / `cntN` scalars give each group's head offset (within the per-token
// row) and head count. These offsets/counts are host-known constants (passed as
// scalars, never device tensors) so the launch stays CUDA-graph capturable.
// Weight slots beyond `num_groups` may be dummies (e.g. == w0); the kernel
// never reads them because `num_groups` bounds the group scan. The main Q/K and
// index-Q/index-K heads are all normed and rotated in one launch; the V /
// index-V heads, lying outside every group, are left untouched.
namespace details {

template <typename PosT, int64_t HEAD_DIM, int64_t ROTARY_DIM, bool kUsePDL>
void qknorm_rope_impl(
    tvm::ffi::TensorView qkv,
    tvm::ffi::TensorView w0,
    tvm::ffi::TensorView w1,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView w3,
    tvm::ffi::TensorView cos_sin_cache,
    tvm::ffi::TensorView positions,
    int32_t off0,
    int32_t cnt0,
    int32_t off1,
    int32_t cnt1,
    int32_t off2,
    int32_t cnt2,
    int32_t off3,
    int32_t cnt3,
    int32_t num_groups,
    float eps,
    const tvm::ffi::TensorView* fp8_group_a,
    int32_t fp8_group_a_id,
    const tvm::ffi::TensorView* fp8_group_b,
    int32_t fp8_group_b_id) {
  using namespace host;
  auto N = SymbolicSize{"num_tokens"};
  auto device = SymbolicDevice{};
  constexpr auto D = HEAD_DIM;
  constexpr auto R = ROTARY_DIM;
  device.set_options<kDLGPU>();

  TensorMatcher({N, -1}).with_strides({-1, 1}).with_dtype<bf16_t>().with_device(device).verify(qkv);
  TensorMatcher({D}).with_dtype<bf16_t>().with_device(device).verify(w0).verify(w1).verify(w2).verify(w3);
  TensorMatcher({-1, R}).with_dtype<fp32_t>().with_device(device).verify(cos_sin_cache);
  TensorMatcher({N}).with_dtype<PosT>().with_device(device).verify(positions);

  const auto num_tokens = N.unwrap();
  const auto qkv_cols = qkv.size(1);
  CHECK_HOST(num_groups >= 1 && num_groups <= kMaxGroups) << num_groups;

  const tvm::ffi::TensorView weights[kMaxGroups] = {w0, w1, w2, w3};
  const int32_t offsets[kMaxGroups] = {off0, off1, off2, off3};
  const int32_t counts[kMaxGroups] = {cnt0, cnt1, cnt2, cnt3};

  auto params = FusedGemmaQKNormParams{};
  params.qkv = static_cast<bf16_t*>(qkv.data_ptr());
  params.cos_sin_cache = static_cast<const float*>(cos_sin_cache.data_ptr());
  params.positions = positions.data_ptr();
  params.num_groups = static_cast<uint32_t>(num_groups);
  params.token_stride = qkv.stride(0);
  params.eps = eps;

  int64_t total_heads = 0;
  for (int32_t i = 0; i < num_groups; ++i) {
    CHECK_HOST(offsets[i] >= 0 && counts[i] > 0) << i << ' ' << offsets[i] << ' ' << counts[i];
    const auto end_head = static_cast<int64_t>(offsets[i]) + counts[i];
    CHECK_HOST(end_head * D <= qkv_cols) << i << ' ' << end_head * D << ' ' << qkv_cols;
    params.weight[i] = static_cast<const bf16_t*>(weights[i].data_ptr());
    params.group_offset[i] = static_cast<uint32_t>(offsets[i]);
    params.group_count[i] = static_cast<uint32_t>(counts[i]);
    total_heads += counts[i];
  }

  auto bind_fp8 = [&](const tvm::ffi::TensorView* out, int32_t group_id) {
    if (out == nullptr) return;
    CHECK_HOST(group_id >= 0 && group_id < num_groups) << group_id << ' ' << num_groups;
    CHECK_HOST(params.fp8_out[group_id] == nullptr) << group_id;
    TensorMatcher({N, counts[group_id], D})  //
        .with_strides({-1, D, 1})
        .with_dtype<fp8_e4m3_t>()
        .with_device(device)
        .verify(*out);
    params.fp8_out[group_id] = static_cast<fp8_e4m3_t*>(out->data_ptr());
    params.fp8_token_stride[group_id] = out->stride(0);
  };
  bind_fp8(fp8_group_a, fp8_group_a_id);
  bind_fp8(fp8_group_b, fp8_group_b_id);

  if (num_tokens == 0) return;
  CHECK_HOST(cos_sin_cache.size(0) > 0);

  using Trait = FusedTrait<PosT, HEAD_DIM, ROTARY_DIM, kUsePDL>;
  constexpr uint32_t kBlockSize = 256u;
  const auto needed_threads = num_tokens * total_heads * device::kWarpThreads;
  CHECK_HOST(needed_threads < std::numeric_limits<uint32_t>::max()) << needed_threads;
  const auto num_blocks = div_ceil(needed_threads, kBlockSize);

  params.num_tokens = static_cast<uint32_t>(num_tokens);
  params.total_heads = static_cast<uint32_t>(total_heads);

  LaunchKernel(static_cast<uint32_t>(num_blocks), kBlockSize, device.unwrap())  //
      .enable_pdl(kUsePDL)(fused_gemma_qknorm_rope_kernel<Trait>, params);
}

}  // namespace details

/// \brief Grouped GemmaRMSNorm + partial NeoX RoPE, in place over `qkv`.
template <typename PosT, int64_t HEAD_DIM, int64_t ROTARY_DIM, bool kUsePDL>
void fused_gemma_qknorm_rope(
    tvm::ffi::TensorView qkv,
    tvm::ffi::TensorView w0,
    tvm::ffi::TensorView w1,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView w3,
    tvm::ffi::TensorView cos_sin_cache,
    tvm::ffi::TensorView positions,
    int32_t off0,
    int32_t cnt0,
    int32_t off1,
    int32_t cnt1,
    int32_t off2,
    int32_t cnt2,
    int32_t off3,
    int32_t cnt3,
    int32_t num_groups,
    float eps) {
  details::qknorm_rope_impl<PosT, HEAD_DIM, ROTARY_DIM, kUsePDL>(
      qkv,
      w0,
      w1,
      w2,
      w3,
      cos_sin_cache,
      positions,
      off0,
      cnt0,
      off1,
      cnt1,
      off2,
      cnt2,
      off3,
      cnt3,
      num_groups,
      eps,
      nullptr,
      -1,
      nullptr,
      -1);
}

/// \brief As above, additionally emitting two groups as dense FP8 tensors.
///
/// `fp8_a` / `fp8_b` are `[num_tokens, group_head_count, head_dim]` fp8_e4m3
/// buffers for groups `group_a` / `group_b`, equal to the BF16 output cast to
/// FP8. The BF16 write-back is kept.
template <typename PosT, int64_t HEAD_DIM, int64_t ROTARY_DIM, bool kUsePDL>
void fused_gemma_qknorm_rope_fp8(
    tvm::ffi::TensorView qkv,
    tvm::ffi::TensorView w0,
    tvm::ffi::TensorView w1,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView w3,
    tvm::ffi::TensorView cos_sin_cache,
    tvm::ffi::TensorView positions,
    tvm::ffi::TensorView fp8_a,
    tvm::ffi::TensorView fp8_b,
    int32_t off0,
    int32_t cnt0,
    int32_t off1,
    int32_t cnt1,
    int32_t off2,
    int32_t cnt2,
    int32_t off3,
    int32_t cnt3,
    int32_t num_groups,
    int32_t group_a,
    int32_t group_b,
    float eps) {
  details::qknorm_rope_impl<PosT, HEAD_DIM, ROTARY_DIM, kUsePDL>(
      qkv,
      w0,
      w1,
      w2,
      w3,
      cos_sin_cache,
      positions,
      off0,
      cnt0,
      off1,
      cnt1,
      off2,
      cnt2,
      off3,
      cnt3,
      num_groups,
      eps,
      &fp8_a,
      group_a,
      &fp8_b,
      group_b);
}

}  // namespace sglang
