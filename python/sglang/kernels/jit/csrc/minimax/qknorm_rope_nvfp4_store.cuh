#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include "fused_gemma_qknorm_rope.cuh"
#include "nvfp4_store_kv_index.cuh"
#include <cstdint>

// The grouped GemmaRMSNorm + partial RoPE of `fused_gemma_qknorm_rope.cuh` and
// the NVFP4 K / V / index-K store of `nvfp4_store_kv_index.cuh` in one launch,
// for a decode row whose fused projection holds [Q | K | V | index-Q | index-K],
// with any number of KV heads (one per rank under attention TP, all of them
// under attention DP) and one index-K head.
//
// One warp per (token, head) job, as in the norm kernel: lane l holds elements
// l, l + 32, l + 64 and l + 96 of the head. A K or index-K job norms and rotates
// its head, writes it back, then quantizes the BF16-rounded result into its
// head's cache row; a V job quantizes the projection's head as it is. A 16-element
// NVFP4 block is one half-warp of one of the lane's four values, so the block
// maximum is a 16-lane shuffle reduction and each even lane packs its value
// with its neighbour's into one payload byte. Scale, multiplier and code come
// from `minimax_nvfp4`'s operation order, so all six cache buffers get the bytes
// the two-kernel chain writes.

namespace sglang {

struct QKNormRopeStoreParams {
  FusedGemmaQKNormParams norm;
  // Caches per stream (Nvfp4Branch): payload [page, head, row, kHeadDim / 2] and
  // scale [page, head, row, kHeadDim / 16]; strides are {page, head, row} bytes
  // (the index cache has no head axis: head stride 0).
  uint8_t* __restrict__ payload[3];
  uint8_t* __restrict__ scale[3];
  int64_t payload_stride[3][3];
  int64_t scale_stride[3][3];
  const int64_t* __restrict__ indices;
  const float* __restrict__ global_scale;
  int32_t group_branch[kMaxGroups];  // the stream a norm group stores to, or -1
  uint32_t v_head;                   // the first V head's offset in the row
  uint32_t num_kv_heads;
  uint32_t page_size;
  // Let the next kernel launch as soon as this one starts. Its own PDL wait
  // still covers every write here, so it may only prepare ahead of that wait.
  bool early_release;
};

namespace qknorm_store {

/// One payload byte from two scaled values: `lo` in the low nibble.
SGL_DEVICE uint8_t f32x2_to_e2m1x2(float lo, float hi) {
  uint32_t out;
  asm volatile(
      "{\n"
      ".reg .b8 b0;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
      "mov.b32 %0, {b0, b0, b0, b0};\n"
      "}"
      : "=r"(out)
      : "f"(lo), "f"(hi));
  return static_cast<uint8_t>(out & 0xffu);
}

/// Quantize the warp's head (lane l: elements l + 32 j) into one cache row.
SGL_DEVICE void store_head(
    const float (&v)[4],
    uint32_t lane,
    float global_scale,
    uint8_t* __restrict__ payload,
    uint8_t* __restrict__ scale) {
  const uint32_t half = lane >> 4;
  const uint32_t pos = lane & 15u;
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    // fabsf of a BF16 value is exact, so the reduction order does not matter.
    float amax = fabsf(v[j]);
#pragma unroll
    for (uint32_t m = 1; m < 16; m <<= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    }
    float sf = minimax_nvfp4::rcp_approx(global_scale) * (amax * minimax_nvfp4::rcp_approx(6.0f));
    const __nv_fp8_e4m3 sf_e4m3 = __nv_fp8_e4m3(sf);
    sf = static_cast<float>(sf_e4m3);
    const float osc = sf != 0.0f ? minimax_nvfp4::rcp_approx(sf * global_scale) : 0.0f;
    const float scaled = v[j] * osc;
    const float next = __shfl_xor_sync(0xffffffffu, scaled, 1);
    const uint32_t block = 2 * j + half;
    if ((pos & 1u) == 0) payload[block * kNvfp4BlockBytes + (pos >> 1)] = f32x2_to_e2m1x2(scaled, next);
    if (pos == 0) scale[block] = sf_e4m3.__x;
  }
}

}  // namespace qknorm_store

template <typename PosT, int64_t kHeadDim, int64_t kRopeDim, bool kUsePDL>
struct QKNormRopeStoreTrait {
  static_assert(kHeadDim == 128 && kRopeDim == 64, "kernel specialized for HEAD_DIM=128, ROTARY_DIM=64");
  static constexpr uint32_t kWorkerSize = device::kWarpThreads;

  SGL_DEVICE static void forward(const QKNormRopeStoreParams& params) {
    using namespace device;
    const auto& np = params.norm;
    const auto tx = threadIdx.x;
    const auto lane_id = tx % kWorkerSize;
    const auto work_id = (blockIdx.x * blockDim.x + tx) / kWorkerSize;
    const auto jobs_per_token = np.total_heads + params.num_kv_heads;  // the norm groups' heads, then V
    if (work_id >= np.num_tokens * jobs_per_token) return;
    const auto token_id = work_id / jobs_per_token;
    const auto job = work_id % jobs_per_token;
    const bool is_v = job >= np.total_heads;

    uint32_t g = 0, base = 0;
    if (!is_v) {
      for (uint32_t i = 0; i < np.num_groups; ++i) {
        const auto cnt = np.group_count[i];
        if (job < base + cnt) {
          g = i;
          break;
        }
        base += cnt;
      }
    }
    // The head inside its group, which is also its head in the cache.
    const auto local_head = is_v ? job - np.total_heads : job - base;
    const auto head_id = (is_v ? params.v_head : np.group_offset[g]) + local_head;
    const int32_t branch = is_v ? static_cast<int32_t>(kMainV) : params.group_branch[g];
    const auto weight = np.weight[g];
    const auto input = np.qkv + token_id * np.token_stride + head_id * kHeadDim;

    const auto idx_0 = lane_id + 0;
    const auto idx_1 = lane_id + 32;
    const auto idx_2 = lane_id + 64;
    const auto idx_3 = lane_id + 96;
    // Everything that does not depend on the projection is read ahead of the PDL
    // wait, while the GEMM before this launch is still finishing: the norm
    // weights and RoPE table (model constants), the position and the cache slot
    // (batch metadata, complete before the GEMM started). Only the projection
    // row itself stays behind the wait.
    if (params.early_release) PDLTriggerSecondary<kUsePDL>();
    const auto w0_bf16 = weight[idx_0];
    const auto w1_bf16 = weight[idx_1];
    const auto w2_bf16 = weight[idx_2];
    const auto w3_bf16 = weight[idx_3];
    const auto rope_idx = static_cast<const PosT*>(np.positions)[token_id];
    const auto cs = np.cos_sin_cache + rope_idx * kRopeDim;
    const auto cos = cs[lane_id];
    const auto sin = cs[lane_id + kRopeDim / 2];
    uint8_t* payload = nullptr;
    uint8_t* scale = nullptr;
    if (branch >= 0) {
      const int64_t loc = params.indices[token_id];
      const int64_t page = loc / params.page_size;
      const int64_t row = loc % params.page_size;
      const auto& ps = params.payload_stride[branch];
      const auto& ss = params.scale_stride[branch];
      payload = params.payload[branch] + page * ps[0] + local_head * ps[1] + row * ps[2];
      scale = params.scale[branch] + page * ss[0] + local_head * ss[1] + row * ss[2];
    }
    const float global_scale = *params.global_scale;
    PDLWaitPrimary<kUsePDL>();

    const auto i0_bf16 = input[idx_0];
    const auto i1_bf16 = input[idx_1];
    const auto i2_bf16 = input[idx_2];
    const auto i3_bf16 = input[idx_3];
    const auto [i0, i1] = cast<fp32x2_t>(bf16x2_t{i0_bf16, i1_bf16});
    const auto [i2, i3] = cast<fp32x2_t>(bf16x2_t{i2_bf16, i3_bf16});
    float out[4] = {i0, i1, i2, i3};  // V: stored as projected

    if (!is_v) {
      // The norm kernel's arithmetic, operation for operation.
      const auto ss = warp::reduce_sum(i0 * i0 + i1 * i1 + i2 * i2 + i3 * i3);
      const auto inv_rms = rsqrtf(ss / static_cast<float>(kHeadDim) + np.eps);
      const auto [w0, w1] = cast<fp32x2_t>(bf16x2_t{w0_bf16, w1_bf16});
      const auto [w2, w3] = cast<fp32x2_t>(bf16x2_t{w2_bf16, w3_bf16});
      const auto n0 = i0 * inv_rms * (1.0f + w0);
      const auto n1 = i1 * inv_rms * (1.0f + w1);
      const auto n2 = i2 * inv_rms * (1.0f + w2);
      const auto n3 = i3 * inv_rms * (1.0f + w3);
      // The contraction the norm kernel compiles to, spelled out: left to the
      // compiler, this kernel's different shape picked another one for o1 and
      // about one written-back BF16 element in 50,000 came out an ulp apart.
      const auto o0 = __fmaf_rn(n0, cos, -__fmul_rn(n1, sin));
      const auto o1 = __fmaf_rn(n1, cos, __fmul_rn(n0, sin));
      const auto [o0_bf16, o1_bf16] = cast<bf16x2_t>(fp32x2_t{o0, o1});
      const auto [o2_bf16, o3_bf16] = cast<bf16x2_t>(fp32x2_t{n2, n3});
      input[idx_0] = o0_bf16;
      input[idx_1] = o1_bf16;
      input[idx_2] = o2_bf16;
      input[idx_3] = o3_bf16;
      const auto fp8 = np.fp8_out[g];
      if (fp8 != nullptr) {
        const auto q = fp8 + token_id * np.fp8_token_stride[g] + local_head * kHeadDim;
        q[idx_0] = cast<fp8_e4m3_t>(o0_bf16);
        q[idx_1] = cast<fp8_e4m3_t>(o1_bf16);
        q[idx_2] = cast<fp8_e4m3_t>(o2_bf16);
        q[idx_3] = cast<fp8_e4m3_t>(o3_bf16);
      }
      // The store reads the rounded BF16 row, as the separate kernel does.
      const auto [r0, r1] = cast<fp32x2_t>(bf16x2_t{o0_bf16, o1_bf16});
      const auto [r2, r3] = cast<fp32x2_t>(bf16x2_t{o2_bf16, o3_bf16});
      out[0] = r0;
      out[1] = r1;
      out[2] = r2;
      out[3] = r3;
    }

    if (branch >= 0) qknorm_store::store_head(out, lane_id, global_scale, payload, scale);
    if (!params.early_release) PDLTriggerSecondary<kUsePDL>();
  }
};

template <typename Trait>
__global__ void qknorm_rope_nvfp4_store_kernel(const __grid_constant__ QKNormRopeStoreParams params) {
  return Trait::forward(params);
}

/// \brief Grouped GemmaRMSNorm + partial RoPE over `qkv` with FP8 Q / index-Q,
/// and the NVFP4 store of K, V and index-K, in one launch.
///
/// The four groups are, in order, Q, K, index-Q and index-K, with `cnt_k` K
/// heads and one index-K head; the `cnt_k` V heads start at `v_head` in the row.
/// The caches are the pool's `[pages, cnt_k, rows, .]` main and
/// `[pages, rows, .]` index buffers; `indices` (int64) are the physical slots.
/// `qkv`, `fp8_q` and `fp8_idx_q` come out as `fused_gemma_qknorm_rope_fp8`
/// leaves them and the caches as `nvfp4_store_kv_index` then would.
/// `indices` and `positions` must be complete before the kernel preceding this
/// launch started (they are read ahead of the PDL wait). `early_release`
/// triggers the next launch at once instead of after the last store.
template <typename PosT, int64_t HEAD_DIM, int64_t ROTARY_DIM, bool kUsePDL>
void qknorm_rope_nvfp4_store(
    tvm::ffi::TensorView qkv,
    tvm::ffi::TensorView w_q,
    tvm::ffi::TensorView w_k,
    tvm::ffi::TensorView w_idx_q,
    tvm::ffi::TensorView w_idx_k,
    tvm::ffi::TensorView cos_sin_cache,
    tvm::ffi::TensorView positions,
    tvm::ffi::TensorView fp8_q,
    tvm::ffi::TensorView fp8_idx_q,
    tvm::ffi::TensorView k_payload,
    tvm::ffi::TensorView k_scale,
    tvm::ffi::TensorView v_payload,
    tvm::ffi::TensorView v_scale,
    tvm::ffi::TensorView idx_k_payload,
    tvm::ffi::TensorView idx_k_scale,
    tvm::ffi::TensorView indices,
    tvm::ffi::TensorView global_scale,
    int64_t off_q,
    int64_t cnt_q,
    int64_t off_k,
    int64_t cnt_k,
    int64_t v_head,
    int64_t off_idx_q,
    int64_t cnt_idx_q,
    int64_t off_idx_k,
    int64_t page_size,
    bool early_release,
    double eps) {
  using namespace host;
  auto N = SymbolicSize{"num_tokens"};
  auto P = SymbolicSize{"pages"};
  auto R = SymbolicSize{"page_size"};
  auto W = SymbolicSize{"row_width"};
  auto GQ = SymbolicSize{"q_heads"};
  auto GI = SymbolicSize{"index_q_heads"};
  auto HK = SymbolicSize{"kv_heads"};
  auto device = SymbolicDevice{};
  constexpr auto D = HEAD_DIM;
  constexpr int64_t kPayloadBytes = HEAD_DIM / 2;
  constexpr int64_t kScaleBytes = HEAD_DIM / kNvfp4BlockSize;
  device.set_options<kDLCUDA>();

  TensorMatcher({N, W}).with_dtype<bf16_t>().with_device(device).verify(qkv);
  TensorMatcher({D}).with_dtype<bf16_t>().with_device(device).verify(w_q).verify(w_k).verify(w_idx_q).verify(w_idx_k);
  TensorMatcher({-1, ROTARY_DIM}).with_dtype<fp32_t>().with_device(device).verify(cos_sin_cache);
  TensorMatcher({N}).with_dtype<PosT>().with_device(device).verify(positions);
  TensorMatcher({N}).with_dtype<int64_t>().with_device(device).verify(indices);
  TensorMatcher({1}).with_dtype<float>().with_device(device).verify(global_scale);
  TensorMatcher({N, GQ, D}).with_strides({-1, D, 1}).with_dtype<fp8_e4m3_t>().with_device(device).verify(fp8_q);
  TensorMatcher({N, GI, D}).with_strides({-1, D, 1}).with_dtype<fp8_e4m3_t>().with_device(device).verify(fp8_idx_q);
  TensorMatcher({P, HK, R, kPayloadBytes})
      .with_strides({-1, -1, kPayloadBytes, 1})
      .with_dtype<uint8_t>()
      .with_device(device)
      .verify(k_payload)
      .verify(v_payload);
  TensorMatcher({P, HK, R, kScaleBytes})
      .with_strides({-1, -1, kScaleBytes, 1})
      .with_dtype<uint8_t>()
      .with_device(device)
      .verify(k_scale)
      .verify(v_scale);
  TensorMatcher({P, R, kPayloadBytes})
      .with_strides({-1, kPayloadBytes, 1})
      .with_dtype<uint8_t>()
      .with_device(device)
      .verify(idx_k_payload);
  TensorMatcher({P, R, kScaleBytes})
      .with_strides({-1, kScaleBytes, 1})
      .with_dtype<uint8_t>()
      .with_device(device)
      .verify(idx_k_scale);
  CHECK_HOST(R.unwrap() == page_size) << "page size " << page_size << " does not match the cache row count "
                                      << R.unwrap();
  CHECK_HOST(cnt_q > 0 && cnt_idx_q > 0) << "the Q and index-Q groups must not be empty";
  CHECK_HOST(cnt_k > 0 && HK.unwrap() == cnt_k) << "the main caches must hold the " << cnt_k << " KV heads";
  CHECK_HOST(GQ.unwrap() == cnt_q && GI.unwrap() == cnt_idx_q) << "the FP8 outputs must hold their group's heads";
  const int64_t row_heads = W.unwrap() / D;
  for (const int64_t last : {off_q + cnt_q, off_k + cnt_k, v_head + cnt_k, off_idx_q + cnt_idx_q, off_idx_k + 1}) {
    CHECK_HOST(last <= row_heads) << "a head lies outside the " << row_heads << "-head projection row";
  }

  auto params = QKNormRopeStoreParams{};
  auto& np = params.norm;
  np.qkv = static_cast<bf16_t*>(qkv.data_ptr());
  np.cos_sin_cache = static_cast<const float*>(cos_sin_cache.data_ptr());
  np.positions = positions.data_ptr();
  np.num_tokens = static_cast<uint32_t>(N.unwrap());
  np.num_groups = kMaxGroups;
  np.token_stride = static_cast<int64_t>(qkv.stride(0));
  np.eps = static_cast<float>(eps);
  const tvm::ffi::TensorView weights[kMaxGroups] = {w_q, w_k, w_idx_q, w_idx_k};
  const int64_t offsets[kMaxGroups] = {off_q, off_k, off_idx_q, off_idx_k};
  const int64_t counts[kMaxGroups] = {cnt_q, cnt_k, cnt_idx_q, 1};
  const int32_t branches[kMaxGroups] = {-1, static_cast<int32_t>(kMainK), -1, static_cast<int32_t>(kIndexK)};
  uint32_t total_heads = 0;
  for (int i = 0; i < kMaxGroups; ++i) {
    np.weight[i] = static_cast<const bf16_t*>(weights[i].data_ptr());
    np.group_offset[i] = static_cast<uint32_t>(offsets[i]);
    np.group_count[i] = static_cast<uint32_t>(counts[i]);
    params.group_branch[i] = branches[i];
    total_heads += static_cast<uint32_t>(counts[i]);
  }
  np.total_heads = total_heads;
  np.fp8_out[0] = static_cast<fp8_e4m3_t*>(fp8_q.data_ptr());
  np.fp8_token_stride[0] = fp8_q.stride(0);
  np.fp8_out[2] = static_cast<fp8_e4m3_t*>(fp8_idx_q.data_ptr());
  np.fp8_token_stride[2] = fp8_idx_q.stride(0);

  // Main caches carry a head axis; the index cache has none.
  const tvm::ffi::TensorView payloads[3] = {k_payload, v_payload, idx_k_payload};
  const tvm::ffi::TensorView scales[3] = {k_scale, v_scale, idx_k_scale};
  for (int b = 0; b < 3; ++b) {
    const bool has_heads = b != kIndexK;
    params.payload[b] = static_cast<uint8_t*>(payloads[b].data_ptr());
    params.scale[b] = static_cast<uint8_t*>(scales[b].data_ptr());
    params.payload_stride[b][0] = payloads[b].stride(0);
    params.payload_stride[b][1] = has_heads ? payloads[b].stride(1) : 0;
    params.payload_stride[b][2] = payloads[b].stride(has_heads ? 2 : 1);
    params.scale_stride[b][0] = scales[b].stride(0);
    params.scale_stride[b][1] = has_heads ? scales[b].stride(1) : 0;
    params.scale_stride[b][2] = scales[b].stride(has_heads ? 2 : 1);
  }
  params.indices = static_cast<const int64_t*>(indices.data_ptr());
  params.global_scale = static_cast<const float*>(global_scale.data_ptr());
  params.v_head = static_cast<uint32_t>(v_head);
  params.num_kv_heads = static_cast<uint32_t>(cnt_k);
  params.page_size = static_cast<uint32_t>(page_size);
  params.early_release = early_release;

  using Trait = QKNormRopeStoreTrait<PosT, HEAD_DIM, ROTARY_DIM, kUsePDL>;
  const auto needed_threads = static_cast<int64_t>(np.num_tokens) * (total_heads + cnt_k) * device::kWarpThreads;
  RuntimeCheck(needed_threads < std::numeric_limits<uint32_t>::max());
  if (needed_threads == 0) return;
  const uint32_t block_size = 256u;
  const uint32_t num_blocks = div_ceil(static_cast<uint32_t>(needed_threads), block_size);
  LaunchKernel(num_blocks, block_size, device.unwrap())  //
      .enable_pdl(kUsePDL)(qknorm_rope_nvfp4_store_kernel<Trait>, params);
}

}  // namespace sglang
