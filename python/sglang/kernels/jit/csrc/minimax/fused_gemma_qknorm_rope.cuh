#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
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

#if SGL_ARCH_BLACKWELL_OR_GREATER
struct FusedGemmaQKNormV256Params {
  bf16_t* __restrict__ qkv;
  const bf16_t* __restrict__ weight[kMaxGroups];
  uint32_t group_offset[kMaxGroups];
  uint32_t group_count[kMaxGroups];
  uint32_t num_groups;
  device::math::fast_mod_div_u32_t total_heads_div{1u};
  fp8_e4m3_t* __restrict__ fp8_out[kMaxGroups];
  int64_t fp8_token_stride[kMaxGroups];
  const float* __restrict__ cos_sin_cache;
  const void* __restrict__ positions;
  uint32_t total_jobs;
  int64_t token_stride;
  float eps;
};

// Blackwell 256-bit vectorized path: 4 threads per 128-dim head, reading/writing
// 16B (rope half 0) + 16B (rope half 1) + 32B (LDG.E.256 / STG.E.256 pass-through),
// 32B cos/sin vectors, 4-lane sub-warp reduction, and fast_mod_div_u32_t.
template <typename PosT, int64_t kHeadDim, int64_t kRopeDim, bool kUsePDL>
__global__ void __launch_bounds__(128)
    fused_gemma_qknorm_rope_v256_kernel(const __grid_constant__ FusedGemmaQKNormV256Params params) {
  using namespace device;
  static_assert(kHeadDim == 128 && kRopeDim == 64, "kernel specialized for HEAD_DIM=128, ROTARY_DIM=64");
  constexpr uint32_t kWorkerSize = 4u;
  constexpr int kRopeElems = 8;   // 8 x 2B = 16B per thread (4 lanes = 32 elements)
  constexpr int kPassElems = 16;  // 16 x 2B = 32B per thread (4 lanes = 64 elements)

  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t lane = tid % kWorkerSize;
  const uint32_t work_id = tid / kWorkerSize;
  if (work_id >= params.total_jobs) return;

  const uint32_t token_id = work_id / params.total_heads_div;
  const uint32_t grouped_head = work_id - token_id * static_cast<uint32_t>(params.total_heads_div);

  uint32_t g = 0, base = 0;
  for (uint32_t i = 0; i < params.num_groups; ++i) {
    const uint32_t cnt = params.group_count[i];
    if (grouped_head < base + cnt) {
      g = i;
      break;
    }
    base += cnt;
  }
  const uint32_t local_head = grouped_head - base;
  const uint32_t head_id = params.group_offset[g] + local_head;
  const bf16_t* weight = params.weight[g];
  bf16_t* input =
      params.qkv + static_cast<int64_t>(token_id) * params.token_stride + static_cast<int64_t>(head_id) * kHeadDim;

  using RopeVec = AlignedVector<bf16_t, kRopeElems>;
  using PassVec = AlignedVector<bf16_t, kPassElems>;
  using CosVec = AlignedVector<float, kRopeElems>;

  // Prefetch static norm weights and rope index before PDL wait.
  RopeVec w0v, w1v;
  PassVec w2v;
  w0v.load(weight, lane);
  w1v.load(weight + 32, lane);
  w2v.load(weight + 64, lane);

  const int64_t rope_idx = static_cast<int64_t>(__ldg(static_cast<const PosT*>(params.positions) + token_id));
  const float* cs = params.cos_sin_cache + rope_idx * kRopeDim;
  CosVec cosv, sinv;
  cosv.load(cs, lane);
  sinv.load(cs + 32, lane);

  PDLWaitPrimary<kUsePDL>();

  RopeVec i0v, i1v;
  PassVec i2v;
  i0v.load(input, lane);
  i1v.load(input + 32, lane);
  i2v.load(input + 64, lane);

  float ss = 0.0f;
  float f0[kRopeElems], f1[kRopeElems], f2[kPassElems];
#pragma unroll
  for (int i = 0; i < kRopeElems; ++i) {
    f0[i] = cast<float>(i0v[i]);
    f1[i] = cast<float>(i1v[i]);
    ss += f0[i] * f0[i] + f1[i] * f1[i];
  }
#pragma unroll
  for (int i = 0; i < kPassElems; ++i) {
    f2[i] = cast<float>(i2v[i]);
    ss += f2[i] * f2[i];
  }
  ss = warp::reduce_sum<kWorkerSize>(ss);
  const float inv_rms = rsqrtf(ss / static_cast<float>(kHeadDim) + params.eps);

  RopeVec o0v, o1v;
  PassVec o2v;
#pragma unroll
  for (int i = 0; i < kRopeElems; ++i) {
    const float n0 = f0[i] * inv_rms * (1.0f + cast<float>(w0v[i]));
    const float n1 = f1[i] * inv_rms * (1.0f + cast<float>(w1v[i]));
    o0v[i] = cast<bf16_t>(n0 * cosv[i] - n1 * sinv[i]);
    o1v[i] = cast<bf16_t>(n1 * cosv[i] + n0 * sinv[i]);
  }
#pragma unroll
  for (int i = 0; i < kPassElems; ++i) {
    const float n2 = f2[i] * inv_rms * (1.0f + cast<float>(w2v[i]));
    o2v[i] = cast<bf16_t>(n2);
  }

  PDLTriggerSecondary<kUsePDL>();

  o0v.store(input, lane);
  o1v.store(input + 32, lane);
  o2v.store(input + 64, lane);

  fp8_e4m3_t* fp8 = params.fp8_out[g];
  if (fp8 != nullptr) {
    fp8_e4m3_t* out =
        fp8 + static_cast<int64_t>(token_id) * params.fp8_token_stride[g] + static_cast<int64_t>(local_head) * kHeadDim;
    AlignedVector<fp8_e4m3_t, kRopeElems> fp0, fp1;
    AlignedVector<fp8_e4m3_t, kPassElems> fp2;
#pragma unroll
    for (int i = 0; i < kRopeElems; ++i) {
      fp0[i] = cast<fp8_e4m3_t>(o0v[i]);
      fp1[i] = cast<fp8_e4m3_t>(o1v[i]);
    }
#pragma unroll
    for (int i = 0; i < kPassElems; ++i) {
      fp2[i] = cast<fp8_e4m3_t>(o2v[i]);
    }
    fp0.store(out, lane);
    fp1.store(out + 32, lane);
    fp2.store(out + 64, lane);
  }
}
#endif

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
    int64_t off0,
    int64_t cnt0,
    int64_t off1,
    int64_t cnt1,
    int64_t off2,
    int64_t cnt2,
    int64_t off3,
    int64_t cnt3,
    int64_t num_groups,
    double eps,
    const tvm::ffi::TensorView* fp8_group_a,
    int64_t fp8_group_a_id,
    const tvm::ffi::TensorView* fp8_group_b,
    int64_t fp8_group_b_id) {
  using namespace host;
  auto N = SymbolicSize{"num_tokens"};
  auto device = SymbolicDevice{};
  constexpr auto D = HEAD_DIM;
  constexpr auto R = ROTARY_DIM;
  device.set_options<kDLGPU>();
  TensorMatcher({N, -1}).with_dtype<bf16_t>().with_device(device).verify(qkv);
  TensorMatcher({D}).with_dtype<bf16_t>().with_device(device).verify(w0).verify(w1).verify(w2).verify(w3);
  TensorMatcher({-1, R}).with_dtype<fp32_t>().with_device(device).verify(cos_sin_cache);
  TensorMatcher({N}).with_dtype<PosT>().with_device(device).verify(positions);

  RuntimeCheck(num_groups >= 1 && num_groups <= kMaxGroups);

  const tvm::ffi::TensorView weights[kMaxGroups] = {w0, w1, w2, w3};
  const int64_t offsets[kMaxGroups] = {off0, off1, off2, off3};
  const int64_t counts[kMaxGroups] = {cnt0, cnt1, cnt2, cnt3};

  auto params = FusedGemmaQKNormParams{};
  params.qkv = static_cast<bf16_t*>(qkv.data_ptr());
  params.cos_sin_cache = static_cast<const float*>(cos_sin_cache.data_ptr());
  params.positions = positions.data_ptr();
  params.num_tokens = static_cast<uint32_t>(N.unwrap());
  params.num_groups = static_cast<uint32_t>(num_groups);
  params.token_stride = static_cast<int64_t>(qkv.stride(0));
  params.eps = static_cast<float>(eps);

  uint32_t total_heads = 0;
  for (int64_t i = 0; i < kMaxGroups; ++i) {
    const auto cnt = (i < num_groups) ? counts[i] : 0;
    params.weight[i] = static_cast<const bf16_t*>(weights[i].data_ptr());
    params.group_offset[i] = static_cast<uint32_t>(i < num_groups ? offsets[i] : 0);
    params.group_count[i] = static_cast<uint32_t>(cnt);
    total_heads += static_cast<uint32_t>(cnt);
  }
  params.total_heads = total_heads;

  auto bind_fp8 = [&](const tvm::ffi::TensorView* out, int64_t group_id) {
    if (out == nullptr) return;
    CHECK_HOST(group_id >= 0 && group_id < num_groups)
        << "fp8 output names group " << group_id << " but only " << num_groups << " are active";
    auto G = SymbolicSize{"fp8_heads"};
    TensorMatcher({N, G, D})  //
        .with_strides({-1, D, 1})
        .with_dtype<fp8_e4m3_t>()
        .with_device(device)
        .verify(*out);
    CHECK_HOST(G.unwrap() == counts[group_id])
        << "fp8 output has " << G.unwrap() << " heads, group " << group_id << " has " << counts[group_id];
    params.fp8_out[group_id] = static_cast<fp8_e4m3_t*>(out->data_ptr());
    params.fp8_token_stride[group_id] = out->stride(0);
  };
  bind_fp8(fp8_group_a, fp8_group_a_id);
  bind_fp8(fp8_group_b, fp8_group_b_id);

  using Trait = FusedTrait<PosT, HEAD_DIM, ROTARY_DIM, kUsePDL>;
  const auto needed_threads = static_cast<int64_t>(params.num_tokens) * total_heads * device::kWarpThreads;
  RuntimeCheck(needed_threads < std::numeric_limits<uint32_t>::max());
  if (needed_threads == 0) return;

#if SGL_ARCH_BLACKWELL_OR_GREATER
  if constexpr (HEAD_DIM == 128 && ROTARY_DIM == 64) {
    const uint32_t total_jobs = params.num_tokens * total_heads;
    bool aligned_v256 = (total_jobs >= 2048u) && (total_heads >= 1u) &&
                        (reinterpret_cast<uintptr_t>(params.qkv) % 32u == 0u) && (params.token_stride % 16 == 0) &&
                        (reinterpret_cast<uintptr_t>(params.cos_sin_cache) % 32u == 0u);
    for (uint32_t i = 0; aligned_v256 && i < params.num_groups; ++i) {
      if (reinterpret_cast<uintptr_t>(params.weight[i]) % 32u != 0u) {
        aligned_v256 = false;
      }
      if (params.fp8_out[i] != nullptr &&
          ((reinterpret_cast<uintptr_t>(params.fp8_out[i]) % 16u != 0u) || (params.fp8_token_stride[i] % 16 != 0))) {
        aligned_v256 = false;
      }
    }
    if (aligned_v256) {
      FusedGemmaQKNormV256Params v256_params{};
      v256_params.qkv = params.qkv;
      for (int i = 0; i < kMaxGroups; ++i) {
        v256_params.weight[i] = params.weight[i];
        v256_params.group_offset[i] = params.group_offset[i];
        v256_params.group_count[i] = params.group_count[i];
        v256_params.fp8_out[i] = params.fp8_out[i];
        v256_params.fp8_token_stride[i] = params.fp8_token_stride[i];
      }
      v256_params.num_groups = params.num_groups;
      v256_params.total_heads_div = device::math::fast_mod_div_u32_t(total_heads);
      v256_params.cos_sin_cache = params.cos_sin_cache;
      v256_params.positions = params.positions;
      v256_params.total_jobs = total_jobs;
      v256_params.token_stride = params.token_stride;
      v256_params.eps = params.eps;
      constexpr uint32_t kV256BlockSize = 128u;
      const uint32_t num_blocks_v256 = div_ceil(total_jobs * 4u, kV256BlockSize);
      LaunchKernel(num_blocks_v256, kV256BlockSize, device.unwrap())
          .enable_pdl(kUsePDL)(fused_gemma_qknorm_rope_v256_kernel<PosT, HEAD_DIM, ROTARY_DIM, kUsePDL>, v256_params);
      return;
    }
  }
#endif

  const uint32_t block_size = 256u;
  const uint32_t num_blocks = div_ceil(static_cast<uint32_t>(needed_threads), block_size);
  LaunchKernel(num_blocks, block_size, device.unwrap())  //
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
    int64_t off0,
    int64_t cnt0,
    int64_t off1,
    int64_t cnt1,
    int64_t off2,
    int64_t cnt2,
    int64_t off3,
    int64_t cnt3,
    int64_t num_groups,
    double eps) {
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
    int64_t off0,
    int64_t cnt0,
    int64_t off1,
    int64_t cnt1,
    int64_t off2,
    int64_t cnt2,
    int64_t off3,
    int64_t cnt3,
    int64_t num_groups,
    int64_t group_a,
    int64_t group_b,
    double eps) {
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
