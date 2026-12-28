#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/tile.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

namespace sglang {

struct HcCombineParams {
  const void* block_output;     // [M, H]
  const void* residual;         // [M, HC * H]
  const void* normed_residual;  // [M, HC * H]
  const void* inject_weight;    // [HC, HC * H]
  void* output;                 // [M, HC * H]
};

/**
 * \brief Fused HyperConnection (gated residual) combine:
 *
 *   a[m, c] = 2 * sigmoid(dot(normed_residual[m, :], inject_weight[c, :]) / kHcCount)
 *   output[m, c*H + i] = residual[m, c*H + i] + a[m, c] * block_output[m, i]
 *
 * One CTA handles one token row. Phase 1 computes the kHcCount gate values with a
 * block reduction over the full HC*H row (fp32 accumulation). Phase 2 streams the
 * HC*H output elements with vectorized 16B accesses; the block_output row is only
 * H elements, so its re-read per branch stays in L2.
 *
 * \tparam kHcCount    Number of hyper-connection branches (4 in production).
 * \tparam kHiddenSize Per-branch hidden size H. HC*H must be a multiple of
 *                     kNumThreads * kVecLen so the row maps exactly onto the CTA.
 * \tparam kUsePDL     Whether to emit the PDL wait/trigger pair.
 * \tparam Float       Element type: bf16_t | fp16_t.
 */
template <int64_t kHcCount, int64_t kHiddenSize, bool kUsePDL, typename Float>
__global__ __launch_bounds__(256) void hc_combine_kernel(const HcCombineParams __grid_constant__ params) {
  using namespace device;
  using Float2 = packed_t<Float>;
  using Storage = AlignedVector<Float2, 4>;  // 8 elements, 16 bytes
  constexpr uint32_t kVecLen = 8;
  constexpr uint32_t kNumThreads = 256;
  constexpr int64_t kRowSize = kHcCount * kHiddenSize;
  constexpr uint32_t kVecsPerRow = kRowSize / kVecLen;            // 1280 for 4x2560
  constexpr uint32_t kVecsPerThread = kVecsPerRow / kNumThreads;  // 5 for 4x2560
  constexpr uint32_t kVecsPerBranch = kHiddenSize / kVecLen;      // 320 for 2560
  constexpr uint32_t kNumWarps = kNumThreads / kWarpThreads;

  const auto gmem = tile::Memory<Storage>::cta(kNumThreads);
  const uint32_t m = blockIdx.x;

  const auto y_ptr = pointer::offset<Float>(params.block_output, static_cast<int64_t>(m) * kHiddenSize);
  const auto r_ptr = pointer::offset<Float>(params.residual, static_cast<int64_t>(m) * kRowSize);
  const auto n_ptr = pointer::offset<Float>(params.normed_residual, static_cast<int64_t>(m) * kRowSize);
  const auto w_ptr = static_cast<const Float*>(params.inject_weight);
  const auto out_ptr = pointer::offset<Float>(params.output, static_cast<int64_t>(m) * kRowSize);

  PDLWaitPrimary<kUsePDL>();

  // Phase 1: gate values a_c, accumulated in fp32 and reduced across the CTA.
  Storage n_vec[kVecsPerThread];
#pragma unroll
  for (uint32_t j = 0; j < kVecsPerThread; ++j) {
    n_vec[j] = gmem.load(n_ptr, j);
  }

  float acc[kHcCount];
#pragma unroll
  for (int c = 0; c < kHcCount; ++c) {
    const auto wc_ptr = w_ptr + static_cast<int64_t>(c) * kRowSize;
    float sum = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < kVecsPerThread; ++j) {
      const Storage w_vec = gmem.load(wc_ptr, j);
#pragma unroll
      for (uint32_t i = 0; i < kVecLen / 2; ++i) {
        const auto [nx, ny] = cast<fp32x2_t>(n_vec[j][i]);
        const auto [wx, wy] = cast<fp32x2_t>(w_vec[i]);
        sum += nx * wx + ny * wy;
      }
    }
    acc[c] = warp::reduce_sum(sum);
  }

  __shared__ float smem[kHcCount][kNumWarps];
  const uint32_t warp_id = threadIdx.x / kWarpThreads;
  const uint32_t lane = threadIdx.x % kWarpThreads;
  if (lane == 0) {
#pragma unroll
    for (int c = 0; c < kHcCount; ++c) {
      smem[c][warp_id] = acc[c];
    }
  }
  __syncthreads();
  __shared__ float a_shared[kHcCount];
  if (threadIdx.x < kHcCount) {
    float total = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < kNumWarps; ++w) {
      total += smem[threadIdx.x][w];
    }
    a_shared[threadIdx.x] = 2.0f / (1.0f + math::exp(-total / kHcCount));
  }
  __syncthreads();

  // Phase 2: stream the output row. Vector `vec_idx` lies entirely inside
  // branch `vec_idx / kVecsPerBranch` (H is a multiple of kVecLen).
#pragma unroll
  for (uint32_t j = 0; j < kVecsPerThread; ++j) {
    const uint32_t vec_idx = threadIdx.x + j * kNumThreads;
    const uint32_t branch = vec_idx / kVecsPerBranch;
    const uint32_t col_in_branch = (vec_idx % kVecsPerBranch) * kVecLen;
    const float a = a_shared[branch];

    const Storage r_vec = gmem.load(r_ptr, j);
    Storage y_vec;
    y_vec.load(y_ptr, col_in_branch / kVecLen);
    Storage out_vec;
#pragma unroll
    for (uint32_t i = 0; i < kVecLen / 2; ++i) {
      const auto [rx, ry] = cast<fp32x2_t>(r_vec[i]);
      const auto [yx, yy] = cast<fp32x2_t>(y_vec[i]);
      out_vec[i] = cast<Float2>(fp32x2_t{rx + a * yx, ry + a * yy});
    }
    gmem.store(out_ptr, out_vec, j);
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <int64_t kHcCount, int64_t kHiddenSize, bool kUsePDL, typename DType>
struct HcCombineKernel {
  static_assert(sizeof(DType) == 2, "HcCombine only supports 2-byte dtypes");
  static_assert(kHcCount > 0, "kHcCount must be positive");
  static_assert(kHiddenSize > 0 && kHiddenSize % 8 == 0, "kHiddenSize must be a multiple of 8");
  static_assert((kHcCount * kHiddenSize) % (256 * 8) == 0, "kHcCount * kHiddenSize must be a multiple of 2048");
  static constexpr auto kernel = hc_combine_kernel<kHcCount, kHiddenSize, kUsePDL, DType>;
  static constexpr uint32_t kBlockSize = 256;

  /**
   * \brief Validate tensors and launch one CTA per token row.
   * \param block_output    [M, H] contiguous
   * \param residual        [M, HC * H] contiguous
   * \param normed_residual [M, HC * H] contiguous, same dtype/device as residual
   * \param inject_weight   [HC, HC * H] contiguous, same dtype/device as residual
   * \param output          [M, HC * H] contiguous, same shape/dtype/device as residual
   */
  static void
  run(const tvm::ffi::TensorView block_output,
      const tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView normed_residual,
      const tvm::ffi::TensorView inject_weight,
      const tvm::ffi::TensorView output) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();

    TensorMatcher({M, kHiddenSize})  // block_output
        .with_dtype<DType>()
        .with_device(device)
        .verify(block_output);
    TensorMatcher({M, kHcCount * kHiddenSize})  // residual, normed_residual, output
        .with_dtype<DType>()
        .with_device(device)
        .verify(residual)
        .verify(normed_residual)
        .verify(output);
    TensorMatcher({kHcCount, kHcCount * kHiddenSize})  // inject_weight
        .with_dtype<DType>()
        .with_device(device)
        .verify(inject_weight);

    const auto params = HcCombineParams{
        .block_output = block_output.data_ptr(),
        .residual = residual.data_ptr(),
        .normed_residual = normed_residual.data_ptr(),
        .inject_weight = inject_weight.data_ptr(),
        .output = output.data_ptr(),
    };

    const auto num_tokens = static_cast<uint32_t>(M.unwrap());
    LaunchKernel(num_tokens, kBlockSize, device.unwrap())  //
        .enable_pdl(kUsePDL)(kernel, params);
  }
};

struct HcCombineSplitParams {
  const void* block_output;
  const void* residual;
  const void* normed_residual;
  const void* inject_weight;
  void* output;
  float* partials;
};

namespace hc_combine_split_detail {

// One CTA per warp of the original kernel: CTA s replays exactly the work of
// threads [32s, 32s+32) of the 256-thread reference, so every float is
// accumulated in the reference order and results stay bit-identical.
constexpr uint32_t kSplit = 8;
constexpr uint32_t kRefThreads = 256;
constexpr uint32_t kGateThreads = 32;
constexpr uint32_t kApplyThreads = 160;
constexpr uint32_t kVecLen = 8;

}  // namespace hc_combine_split_detail

/**
 * \brief Stage 1 of the split combine: partial gate dots over a K slice.
 *
 * Grid is (rows, kSplit) so the [HC, HC*H] inject weight is read once across
 * the whole grid instead of once per row, and the row's traffic is spread over
 * kSplit CTAs. Each CTA writes its own partials slot, so no atomics and no
 * buffer clearing are needed.
 */
template <int64_t kHcCount, int64_t kHiddenSize, bool kUsePDL, typename Float>
__global__ __launch_bounds__(hc_combine_split_detail::kGateThreads) void hc_combine_gate_kernel(
    const HcCombineSplitParams __grid_constant__ params) {
  using namespace device;
  using namespace hc_combine_split_detail;
  using Float2 = packed_t<Float>;
  using Storage = AlignedVector<Float2, 4>;
  constexpr uint32_t kVecLen = 8;
  constexpr int64_t kRowSize = kHcCount * kHiddenSize;
  constexpr uint32_t kVecsPerRow = kRowSize / kVecLen;
  constexpr uint32_t kVecsPerThread = kVecsPerRow / kRefThreads;
  static_assert(kVecsPerRow % kRefThreads == 0);
  static_assert(kRefThreads / kGateThreads == kSplit);

  const uint32_t m = blockIdx.x;
  const uint32_t split = blockIdx.y / kHcCount;
  const uint32_t c = blockIdx.y % kHcCount;
  const uint32_t ref_tid = split * kGateThreads + threadIdx.x;

  const auto n_ptr = pointer::offset<Float>(params.normed_residual, static_cast<int64_t>(m) * kRowSize);
  const auto w_ptr = static_cast<const Float*>(params.inject_weight);

  PDLWaitPrimary<kUsePDL>();

  Storage n_vec[kVecsPerThread];
#pragma unroll
  for (uint32_t j = 0; j < kVecsPerThread; ++j) {
    n_vec[j].load(n_ptr, ref_tid + j * kRefThreads);
  }

  {
    const auto wc_ptr = w_ptr + static_cast<int64_t>(c) * kRowSize;
    float sum = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < kVecsPerThread; ++j) {
      Storage w_vec;
      w_vec.load(wc_ptr, ref_tid + j * kRefThreads);
#pragma unroll
      for (uint32_t i = 0; i < kVecLen / 2; ++i) {
        const auto [nx, ny] = cast<fp32x2_t>(n_vec[j][i]);
        const auto [wx, wy] = cast<fp32x2_t>(w_vec[i]);
        sum += nx * wx + ny * wy;
      }
    }
    sum = warp::reduce_sum(sum);
    if (threadIdx.x == 0) {
      params.partials[(static_cast<int64_t>(m) * kSplit + split) * kHcCount + c] = sum;
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

/**
 * \brief Stage 2: reduce the partial dots and stream the combined row.
 *
 * Each CTA owns one contiguous vector slice of the row. kSplit divides
 * kHiddenSize, so a slice never straddles two branches and the gate is a
 * per-CTA scalar.
 */
template <int64_t kHcCount, int64_t kHiddenSize, bool kUsePDL, typename Float>
__global__ __launch_bounds__(hc_combine_split_detail::kApplyThreads) void hc_combine_apply_kernel(
    const HcCombineSplitParams __grid_constant__ params) {
  using namespace device;
  using namespace hc_combine_split_detail;
  using Float2 = packed_t<Float>;
  using Storage = AlignedVector<Float2, 4>;
  constexpr int64_t kRowSize = kHcCount * kHiddenSize;
  constexpr uint32_t kVecsPerRow = kRowSize / kVecLen;
  constexpr uint32_t kVecsPerSplit = kVecsPerRow / kSplit;
  constexpr uint32_t kVecsPerThread = kVecsPerSplit / kApplyThreads;
  constexpr uint32_t kVecsPerBranch = kHiddenSize / kVecLen;
  static_assert(kVecsPerBranch % kVecsPerSplit == 0);

  const uint32_t m = blockIdx.x;
  const uint32_t split = blockIdx.y;
  const uint32_t vec_base = split * kVecsPerSplit;
  const uint32_t branch = vec_base / kVecsPerBranch;

  const auto y_ptr = pointer::offset<Float>(params.block_output, static_cast<int64_t>(m) * kHiddenSize);
  const auto r_ptr = pointer::offset<Float>(params.residual, static_cast<int64_t>(m) * kRowSize);
  const auto out_ptr = pointer::offset<Float>(params.output, static_cast<int64_t>(m) * kRowSize);

  PDLWaitPrimary<kUsePDL>();

  float total = 0.0f;
#pragma unroll
  for (uint32_t s = 0; s < kSplit; ++s) {
    total += params.partials[(static_cast<int64_t>(m) * kSplit + s) * kHcCount + branch];
  }
  const float a = 2.0f / (1.0f + math::exp(-total / kHcCount));

#pragma unroll
  for (uint32_t j = 0; j < kVecsPerThread; ++j) {
    const uint32_t vec_idx = vec_base + threadIdx.x + j * kApplyThreads;
    const uint32_t col_in_branch = (vec_idx % kVecsPerBranch);
    Storage r_vec;
    r_vec.load(r_ptr, vec_idx);
    Storage y_vec;
    y_vec.load(y_ptr, col_in_branch);
    Storage out_vec;
#pragma unroll
    for (uint32_t i = 0; i < kVecLen / 2; ++i) {
      const auto [rx, ry] = cast<fp32x2_t>(r_vec[i]);
      const auto [yx, yy] = cast<fp32x2_t>(y_vec[i]);
      out_vec[i] = cast<Float2>(fp32x2_t{rx + a * yx, ry + a * yy});
    }
    out_vec.store(out_ptr, vec_idx);
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <int64_t kHcCount, int64_t kHiddenSize, bool kUsePDL, typename DType>
struct HcCombineSplitKernel {
  static_assert(sizeof(DType) == 2, "HcCombine only supports 2-byte dtypes");
  static constexpr auto gate_kernel = hc_combine_gate_kernel<kHcCount, kHiddenSize, kUsePDL, DType>;
  static constexpr auto apply_kernel = hc_combine_apply_kernel<kHcCount, kHiddenSize, kUsePDL, DType>;

  static void
  run(const tvm::ffi::TensorView block_output,
      const tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView normed_residual,
      const tvm::ffi::TensorView inject_weight,
      const tvm::ffi::TensorView output,
      const tvm::ffi::TensorView partials) {
    using namespace host;
    using namespace hc_combine_split_detail;
    auto M = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();

    TensorMatcher({M, kHiddenSize}).with_dtype<DType>().with_device(device).verify(block_output);
    TensorMatcher({M, kHcCount * kHiddenSize})
        .with_dtype<DType>()
        .with_device(device)
        .verify(residual)
        .verify(normed_residual)
        .verify(output);
    TensorMatcher({kHcCount, kHcCount * kHiddenSize}).with_dtype<DType>().with_device(device).verify(inject_weight);
    auto part_rows = SymbolicSize{"partial_rows"};
    TensorMatcher({part_rows, kSplit, kHcCount}).with_dtype<fp32_t>().with_device(device).verify(partials);

    const auto params = HcCombineSplitParams{
        .block_output = block_output.data_ptr(),
        .residual = residual.data_ptr(),
        .normed_residual = normed_residual.data_ptr(),
        .inject_weight = inject_weight.data_ptr(),
        .output = output.data_ptr(),
        .partials = static_cast<float*>(partials.data_ptr()),
    };

    const auto num_tokens = static_cast<uint32_t>(M.unwrap());
    LaunchKernel(dim3(num_tokens, kSplit * kHcCount, 1), kGateThreads, device.unwrap())
        .enable_pdl(kUsePDL)(gate_kernel, params);
    LaunchKernel(dim3(num_tokens, kSplit, 1), kApplyThreads, device.unwrap()).enable_pdl(kUsePDL)(apply_kernel, params);
  }
};

struct HcCombineNormParams {
  const void* block_output;     // [M, H]
  const void* residual;         // [M, HC * H]
  const void* normed_residual;  // [M, HC * H]
  const void* inject_weight;    // [HC, HC * H]
  const void* norm_weight;      // [HC * H]
  void* output;                 // [M, HC * H]
  void* normed_output;          // [M, HC * H]
  float eps;
};

/**
 * \brief Fused HyperConnection combine + next-sublayer GroupedGemmaRMSNorm.
 *
 * Produces bit-identical `output` to `hc_combine_kernel` and applies per-branch
 * Gemma RMSNorm (`x * rsqrt(mean(x^2) + eps) * (1 + w)`) directly from the
 * register-resident BF16-rounded combined values without re-reading `output`
 * from global memory.
 *
 * Requires `kHiddenSize % (256 * 8) == 0` so each branch maps evenly onto all
 * 256 threads of the CTA.
 */
template <int64_t kHcCount, int64_t kHiddenSize, bool kUsePDL, typename Float>
__global__ __launch_bounds__(256) void hc_combine_norm_kernel(const HcCombineNormParams __grid_constant__ params) {
  using namespace device;
  using Float2 = packed_t<Float>;
  using Storage = AlignedVector<Float2, 4>;  // 8 elements, 16 bytes
  constexpr uint32_t kVecLen = 8;
  constexpr uint32_t kNumThreads = 256;
  constexpr int64_t kRowSize = kHcCount * kHiddenSize;
  constexpr uint32_t kVecsPerRow = kRowSize / kVecLen;
  constexpr uint32_t kVecsPerThread = kVecsPerRow / kNumThreads;
  constexpr uint32_t kVecsPerBranch = kHiddenSize / kVecLen;
  constexpr uint32_t kVecsPerBranchPerThread = kVecsPerBranch / kNumThreads;
  constexpr uint32_t kNumWarps = kNumThreads / kWarpThreads;
  static_assert(kVecsPerBranch % kNumThreads == 0);

  const auto gmem = tile::Memory<Storage>::cta(kNumThreads);
  const uint32_t m = blockIdx.x;

  const auto y_ptr = pointer::offset<Float>(params.block_output, static_cast<int64_t>(m) * kHiddenSize);
  const auto r_ptr = pointer::offset<Float>(params.residual, static_cast<int64_t>(m) * kRowSize);
  const auto n_ptr = pointer::offset<Float>(params.normed_residual, static_cast<int64_t>(m) * kRowSize);
  const auto w_ptr = static_cast<const Float*>(params.inject_weight);
  const auto norm_w_ptr = static_cast<const Float*>(params.norm_weight);
  const auto out_ptr = pointer::offset<Float>(params.output, static_cast<int64_t>(m) * kRowSize);
  const auto normed_out_ptr = pointer::offset<Float>(params.normed_output, static_cast<int64_t>(m) * kRowSize);

  PDLWaitPrimary<kUsePDL>();

  // Phase 1: gate values a_c (identical reduction order to hc_combine_kernel).
  Storage n_vec[kVecsPerThread];
#pragma unroll
  for (uint32_t j = 0; j < kVecsPerThread; ++j) {
    n_vec[j] = gmem.load(n_ptr, j);
  }

  float acc[kHcCount];
#pragma unroll
  for (int c = 0; c < kHcCount; ++c) {
    const auto wc_ptr = w_ptr + static_cast<int64_t>(c) * kRowSize;
    float sum = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < kVecsPerThread; ++j) {
      const Storage w_vec = gmem.load(wc_ptr, j);
#pragma unroll
      for (uint32_t i = 0; i < kVecLen / 2; ++i) {
        const auto [nx, ny] = cast<fp32x2_t>(n_vec[j][i]);
        const auto [wx, wy] = cast<fp32x2_t>(w_vec[i]);
        sum += nx * wx + ny * wy;
      }
    }
    acc[c] = warp::reduce_sum(sum);
  }

  __shared__ float smem[kHcCount][kNumWarps];
  const uint32_t warp_id = threadIdx.x / kWarpThreads;
  const uint32_t lane = threadIdx.x % kWarpThreads;
  if (lane == 0) {
#pragma unroll
    for (int c = 0; c < kHcCount; ++c) {
      smem[c][warp_id] = acc[c];
    }
  }
  __syncthreads();
  __shared__ float a_shared[kHcCount];
  if (threadIdx.x < kHcCount) {
    float total = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < kNumWarps; ++w) {
      total += smem[threadIdx.x][w];
    }
    a_shared[threadIdx.x] = 2.0f / (1.0f + math::exp(-total / kHcCount));
  }
  __syncthreads();

  // Phase 2: load block_output once, combine per branch, store combined output,
  // and accumulate per-branch sum of squares from the rounded output.
  Storage y_vecs[kVecsPerBranchPerThread];
#pragma unroll
  for (uint32_t jb = 0; jb < kVecsPerBranchPerThread; ++jb) {
    y_vecs[jb] = gmem.load(y_ptr, jb);
  }

  Storage out_vecs[kHcCount][kVecsPerBranchPerThread];
  float sq_acc[kHcCount];
#pragma unroll
  for (int c = 0; c < kHcCount; ++c) {
    const float a = a_shared[c];
    float sq = 0.0f;
#pragma unroll
    for (uint32_t jb = 0; jb < kVecsPerBranchPerThread; ++jb) {
      const uint32_t j = static_cast<uint32_t>(c) * kVecsPerBranchPerThread + jb;
      const Storage r_vec = gmem.load(r_ptr, j);
      Storage out_vec;
#pragma unroll
      for (uint32_t i = 0; i < kVecLen / 2; ++i) {
        const auto [rx, ry] = cast<fp32x2_t>(r_vec[i]);
        const auto [yx, yy] = cast<fp32x2_t>(y_vecs[jb][i]);
        out_vec[i] = cast<Float2>(fp32x2_t{rx + a * yx, ry + a * yy});
        const auto [ox, oy] = cast<fp32x2_t>(out_vec[i]);
        sq += ox * ox + oy * oy;
      }
      gmem.store(out_ptr, out_vec, j);
      out_vecs[c][jb] = out_vec;
    }
    sq_acc[c] = warp::reduce_sum(sq);
  }

  if (lane == 0) {
#pragma unroll
    for (int c = 0; c < kHcCount; ++c) {
      smem[c][warp_id] = sq_acc[c];
    }
  }
  __syncthreads();
  __shared__ float inv_rms_shared[kHcCount];
  if (threadIdx.x < kHcCount) {
    float total_sq = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < kNumWarps; ++w) {
      total_sq += smem[threadIdx.x][w];
    }
    inv_rms_shared[threadIdx.x] = math::rsqrt(total_sq / static_cast<float>(kHiddenSize) + params.eps);
  }
  __syncthreads();

  // Phase 3: apply Gemma RMSNorm from registers and store normalized output.
#pragma unroll
  for (int c = 0; c < kHcCount; ++c) {
    const float inv_rms = inv_rms_shared[c];
#pragma unroll
    for (uint32_t jb = 0; jb < kVecsPerBranchPerThread; ++jb) {
      const uint32_t j = static_cast<uint32_t>(c) * kVecsPerBranchPerThread + jb;
      const Storage nw_vec = gmem.load(norm_w_ptr, j);
      Storage norm_vec;
#pragma unroll
      for (uint32_t i = 0; i < kVecLen / 2; ++i) {
        const auto [ox, oy] = cast<fp32x2_t>(out_vecs[c][jb][i]);
        const auto [wx, wy] = cast<fp32x2_t>(nw_vec[i]);
        norm_vec[i] = cast<Float2>(fp32x2_t{ox * inv_rms * (1.0f + wx), oy * inv_rms * (1.0f + wy)});
      }
      gmem.store(normed_out_ptr, norm_vec, j);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL>
__global__
__launch_bounds__(128, 4) void hc_combine_norm_v128_bf16_kernel(const HcCombineNormParams __grid_constant__ params) {
  using namespace device;
  const uint32_t m = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31;

  const auto* __restrict__ y_ptr = reinterpret_cast<const float4*>(
      static_cast<const __nv_bfloat16*>(params.block_output) + static_cast<int64_t>(m) * 2048);
  const auto* __restrict__ r_ptr = reinterpret_cast<const float4*>(
      static_cast<const __nv_bfloat16*>(params.residual) + static_cast<int64_t>(m) * 8192);
  const auto* __restrict__ n_ptr = reinterpret_cast<const float4*>(
      static_cast<const __nv_bfloat16*>(params.normed_residual) + static_cast<int64_t>(m) * 8192);
  const auto* __restrict__ w_ptr =
      reinterpret_cast<const float4*>(static_cast<const __nv_bfloat16*>(params.inject_weight));
  const auto* __restrict__ nw_ptr =
      reinterpret_cast<const float4*>(static_cast<const __nv_bfloat16*>(params.norm_weight));
  auto* __restrict__ out_ptr =
      reinterpret_cast<float4*>(static_cast<__nv_bfloat16*>(params.output) + static_cast<int64_t>(m) * 8192);
  auto* __restrict__ nout_ptr =
      reinterpret_cast<float4*>(static_cast<__nv_bfloat16*>(params.normed_output) + static_cast<int64_t>(m) * 8192);

  PDLWaitPrimary<kUsePDL>();

  float4 n_vec[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    n_vec[j] = __ldg(n_ptr + j * 128 + tid);
  }
  float4 y_vec[2];
  y_vec[0] = __ldg(y_ptr + tid);
  y_vec[1] = __ldg(y_ptr + 128 + tid);

  float acc[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const float4* wc = w_ptr + static_cast<int64_t>(c) * 1024;
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float4 wv = __ldg(wc + j * 128 + tid);
      const auto* nb = reinterpret_cast<const __nv_bfloat162*>(&n_vec[j]);
      const auto* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 nf = __bfloat1622float2(nb[i]);
        float2 wf = __bfloat1622float2(wb[i]);
        sum = fmaf(nf.x, wf.x, sum);
        sum = fmaf(nf.y, wf.y, sum);
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }
    acc[c] = sum;
  }

  __shared__ float smem_gate[4][4];
  __shared__ float smem_sq[4][4];
  if (lane == 0) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      smem_gate[c][warp] = acc[c];
    }
  }
  float4 r_vec[4][2];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    r_vec[c][0] = __ldg(r_ptr + (c * 2 + 0) * 128 + tid);
    r_vec[c][1] = __ldg(r_ptr + (c * 2 + 1) * 128 + tid);
  }
  __syncthreads();

  float a_val[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    float tot = smem_gate[c][0] + smem_gate[c][1] + smem_gate[c][2] + smem_gate[c][3];
    a_val[c] = 2.0f / (1.0f + math::exp(-tot * 0.25f));
  }

  float4 out_vec[4][2];
  float sq_acc[4];
  const auto* yb0 = reinterpret_cast<const __nv_bfloat162*>(&y_vec[0]);
  const auto* yb1 = reinterpret_cast<const __nv_bfloat162*>(&y_vec[1]);
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    float a = a_val[c];
    float sq = 0.0f;
#pragma unroll
    for (int jb = 0; jb < 2; ++jb) {
      const auto* rb = reinterpret_cast<const __nv_bfloat162*>(&r_vec[c][jb]);
      const auto* yb = (jb == 0) ? yb0 : yb1;
      __nv_bfloat162 ob[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 rf = __bfloat1622float2(rb[i]);
        float2 yf = __bfloat1622float2(yb[i]);
        __nv_bfloat162 o2 = __floats2bfloat162_rn(fmaf(a, yf.x, rf.x), fmaf(a, yf.y, rf.y));
        ob[i] = o2;
        float2 of = __bfloat1622float2(o2);
        sq = fmaf(of.x, of.x, sq);
        sq = fmaf(of.y, of.y, sq);
      }
      out_vec[c][jb] = *reinterpret_cast<float4*>(ob);
      out_ptr[(c * 2 + jb) * 128 + tid] = out_vec[c][jb];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sq += __shfl_xor_sync(0xffffffffu, sq, off);
    }
    sq_acc[c] = sq;
  }

  if (lane == 0) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      smem_sq[c][warp] = sq_acc[c];
    }
  }
  float4 nw_vec[4][2];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    nw_vec[c][0] = __ldg(nw_ptr + (c * 2 + 0) * 128 + tid);
    nw_vec[c][1] = __ldg(nw_ptr + (c * 2 + 1) * 128 + tid);
  }
  __syncthreads();

#pragma unroll
  for (int c = 0; c < 4; ++c) {
    float tot_sq = smem_sq[c][0] + smem_sq[c][1] + smem_sq[c][2] + smem_sq[c][3];
    float inv_rms = math::rsqrt(tot_sq * (1.0f / 2048.0f) + params.eps);
#pragma unroll
    for (int jb = 0; jb < 2; ++jb) {
      const auto* ob = reinterpret_cast<const __nv_bfloat162*>(&out_vec[c][jb]);
      const auto* nwb = reinterpret_cast<const __nv_bfloat162*>(&nw_vec[c][jb]);
      __nv_bfloat162 nob[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 of = __bfloat1622float2(ob[i]);
        float2 wf = __bfloat1622float2(nwb[i]);
        nob[i] = __floats2bfloat162_rn(of.x * inv_rms * (1.0f + wf.x), of.y * inv_rms * (1.0f + wf.y));
      }
      nout_ptr[(c * 2 + jb) * 128 + tid] = *reinterpret_cast<float4*>(nob);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <int64_t kHcCount, int64_t kHiddenSize, bool kUsePDL, typename DType>
struct HcCombineNormKernel {
  static_assert(sizeof(DType) == 2, "HcCombineNorm only supports 2-byte dtypes");
  static_assert(kHcCount > 0, "kHcCount must be positive");
  static_assert(kHiddenSize > 0 && kHiddenSize % 2048 == 0, "kHiddenSize must be a multiple of 2048");
  static constexpr auto kernel = hc_combine_norm_kernel<kHcCount, kHiddenSize, kUsePDL, DType>;
  static constexpr uint32_t kBlockSize = 256;

  static void
  run(const tvm::ffi::TensorView block_output,
      const tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView normed_residual,
      const tvm::ffi::TensorView inject_weight,
      const tvm::ffi::TensorView norm_weight,
      const tvm::ffi::TensorView output,
      const tvm::ffi::TensorView normed_output,
      float eps) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();

    TensorMatcher({M, kHiddenSize}).with_dtype<DType>().with_device(device).ensure_alignment(16).verify(block_output);
    TensorMatcher({M, kHcCount * kHiddenSize})
        .with_dtype<DType>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(residual)
        .verify(normed_residual)
        .verify(output)
        .verify(normed_output);
    TensorMatcher({kHcCount, kHcCount * kHiddenSize})
        .with_dtype<DType>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(inject_weight);
    TensorMatcher({kHcCount * kHiddenSize})
        .with_dtype<DType>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(norm_weight);

    const auto params = HcCombineNormParams{
        .block_output = block_output.data_ptr(),
        .residual = residual.data_ptr(),
        .normed_residual = normed_residual.data_ptr(),
        .inject_weight = inject_weight.data_ptr(),
        .norm_weight = norm_weight.data_ptr(),
        .output = output.data_ptr(),
        .normed_output = normed_output.data_ptr(),
        .eps = eps,
    };

    const auto num_tokens = static_cast<uint32_t>(M.unwrap());
    if constexpr (kHcCount == 4 && kHiddenSize == 2048 && std::is_same_v<DType, __nv_bfloat16>) {
      LaunchKernel(num_tokens, 128u, device.unwrap())
          .enable_pdl(kUsePDL)(hc_combine_norm_v128_bf16_kernel<kUsePDL>, params);
    } else {
      LaunchKernel(num_tokens, kBlockSize, device.unwrap()).enable_pdl(kUsePDL)(kernel, params);
    }
  }
};

}  // namespace sglang
