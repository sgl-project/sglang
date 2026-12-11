// Top-k expert-output sum: out[M, K] = sum_j in[M, topk, K] * scale.
//
// Replaces sgl_kernel's moe_sum_reduce_kernel_general (~5.7us at decode
// shapes [1, 16, 3584]) with a straightforward vectorized pass (~1.5us):
// one thread per 8-element vector of K, looping the topk rows in fp32.
// At [8, 10, 2560] a block of 64 threads (40 CTAs) is the sweet spot; 32 (80
// CTAs) is no faster and 128/256 are slower.

#include <sgl_kernel/tensor.h>  // For TensorMatcher, SymbolicSize, SymbolicDevice
#include <sgl_kernel/utils.h>   // For RuntimeCheck

#include <sgl_kernel/type.cuh>   // For bf16_t, fp32_t, device::cast
#include <sgl_kernel/utils.cuh>  // For LaunchKernel
#include <sgl_kernel/vec.cuh>    // For AlignedVector

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

struct TopkSumParams {
  const bf16_t* __restrict__ in;  // [M, topk, K] contiguous
  bf16_t* __restrict__ out;       // [M, K] contiguous
  uint32_t M;
  uint32_t K;
  uint32_t topk;
  float scale;
};

template <int kThreads, bool kUsePDL>
__global__ void topk_sum_kernel(const TopkSumParams __grid_constant__ params) {
  using namespace device;

  constexpr int kVecN = 8;  // 8 bf16 = 128 bits
  using vec_bf16_t = AlignedVector<bf16_t, kVecN>;

  // Rows span gridDim.y x gridDim.z: gridDim.y alone caps at 65535 rows.
  const uint32_t m = blockIdx.y + blockIdx.z * gridDim.y;
  if (m >= params.M) return;
  const uint32_t v = blockIdx.x * kThreads + threadIdx.x;
  const uint32_t n_vecs = params.K / kVecN;
  if (v >= n_vecs) return;

  const bf16_t* base = params.in + static_cast<int64_t>(m) * params.topk * params.K;

  PDLWaitPrimary<kUsePDL>();

  float acc[kVecN];
#pragma unroll
  for (int i = 0; i < kVecN; ++i) {
    acc[i] = 0.0f;
  }
  // 4 rows in flight: at decode (topk=10) the dependent vector load was the whole cost.
#pragma unroll 4
  for (uint32_t j = 0; j < params.topk; ++j) {
    vec_bf16_t x;
    x.load(base + static_cast<int64_t>(j) * params.K, v);
#pragma unroll
    for (int i = 0; i < kVecN; ++i) {
      acc[i] += cast<fp32_t>(x[i]);
    }
  }

  vec_bf16_t o;
#pragma unroll
  for (int i = 0; i < kVecN; ++i) {
    o[i] = cast<bf16_t>(acc[i] * params.scale);
  }
  o.store(params.out + static_cast<int64_t>(m) * params.K, v);

  PDLTriggerSecondary<kUsePDL>();
}

template <int kThreads, bool kUsePDL>
struct TopkSumKernel {
  static constexpr auto kernel = topk_sum_kernel<kThreads, kUsePDL>;

  static void run(const tvm::ffi::TensorView in, const tvm::ffi::TensorView out, float scale) {
    using namespace host;

    auto M_ = SymbolicSize{"num_tokens"};
    auto T_ = SymbolicSize{"topk"};
    auto K_ = SymbolicSize{"hidden"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();

    TensorMatcher({M_, T_, K_}).with_dtype<bf16_t>().with_device(device).verify(in);
    TensorMatcher({M_, K_}).with_dtype<bf16_t>().with_device(device).verify(out);

    const auto M = static_cast<uint32_t>(M_.unwrap());
    const auto topk = static_cast<uint32_t>(T_.unwrap());
    const auto K = static_cast<uint32_t>(K_.unwrap());

    RuntimeCheck(K % 8 == 0, "K must be divisible by 8 for vectorized loads");
    if (M == 0) return;

    const auto params = TopkSumParams{
        .in = static_cast<const bf16_t*>(in.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .M = M,
        .K = K,
        .topk = topk,
        .scale = scale,
    };

    const uint32_t n_vecs = K / 8;
    // CUDA limits gridDim.y to 65535; fold larger M into gridDim.z.
    constexpr uint32_t kMaxGridY = 65535;
    const uint32_t grid_z = (M + kMaxGridY - 1) / kMaxGridY;
    const uint32_t grid_y = (M + grid_z - 1) / grid_z;
    dim3 grid((n_vecs + kThreads - 1) / kThreads, grid_y, grid_z);
    LaunchKernel(grid, kThreads, device.unwrap()).enable_pdl(kUsePDL)(kernel, params);
  }
};

template <typename idx_t>
struct TopkSumMaskedParams {
  const bf16_t* __restrict__ in;       // [M, topk, K] contiguous
  const idx_t* __restrict__ topk_ids;  // [M, topk] contiguous; < 0 marks inactive route
  bf16_t* __restrict__ out;            // [M, K] contiguous
  uint32_t K;
  uint32_t topk;
  float scale;
};

template <int kThreads, bool kUsePDL, typename idx_t>
__global__ void topk_sum_masked_kernel(const TopkSumMaskedParams<idx_t> __grid_constant__ params) {
  using namespace device;

  constexpr int kVecN = 8;  // 8 bf16 = 128 bits
  using vec_bf16_t = AlignedVector<bf16_t, kVecN>;

  const uint32_t m = blockIdx.x;
  const uint32_t v = blockIdx.y * kThreads + threadIdx.x;
  const uint32_t n_vecs = params.K / kVecN;
  if (v >= n_vecs) return;

  const bf16_t* base = params.in + static_cast<int64_t>(m) * params.topk * params.K;
  const idx_t* ids_row = params.topk_ids + static_cast<int64_t>(m) * params.topk;

  PDLWaitPrimary<kUsePDL>();

  float acc[kVecN];
#pragma unroll
  for (int i = 0; i < kVecN; ++i) {
    acc[i] = 0.0f;
  }
  for (uint32_t j = 0; j < params.topk; ++j) {
    if (ids_row[j] < 0) continue;
    vec_bf16_t x;
    x.load(base + static_cast<int64_t>(j) * params.K, v);
#pragma unroll
    for (int i = 0; i < kVecN; ++i) {
      acc[i] += cast<fp32_t>(x[i]);
    }
  }

  vec_bf16_t o;
#pragma unroll
  for (int i = 0; i < kVecN; ++i) {
    o[i] = cast<bf16_t>(acc[i] * params.scale);
  }
  o.store(params.out + static_cast<int64_t>(m) * params.K, v);

  PDLTriggerSecondary<kUsePDL>();
}

template <int kThreads, bool kUsePDL, typename idx_t>
struct TopkSumMaskedKernel {
  static constexpr auto kernel = topk_sum_masked_kernel<kThreads, kUsePDL, idx_t>;

  static void
  run(const tvm::ffi::TensorView in, const tvm::ffi::TensorView topk_ids, const tvm::ffi::TensorView out, float scale) {
    using namespace host;

    auto M_ = SymbolicSize{"num_tokens"};
    auto T_ = SymbolicSize{"topk"};
    auto K_ = SymbolicSize{"hidden"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();

    TensorMatcher({M_, T_, K_}).with_dtype<bf16_t>().with_device(device).verify(in);
    TensorMatcher({M_, T_}).with_dtype<idx_t>().with_device(device).verify(topk_ids);
    TensorMatcher({M_, K_}).with_dtype<bf16_t>().with_device(device).verify(out);

    const auto M = static_cast<uint32_t>(M_.unwrap());
    const auto topk = static_cast<uint32_t>(T_.unwrap());
    const auto K = static_cast<uint32_t>(K_.unwrap());

    RuntimeCheck(K % 8 == 0, "K must be divisible by 8 for vectorized loads");
    if (M == 0) return;

    const auto params = TopkSumMaskedParams<idx_t>{
        .in = static_cast<const bf16_t*>(in.data_ptr()),
        .topk_ids = static_cast<const idx_t*>(topk_ids.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .K = K,
        .topk = topk,
        .scale = scale,
    };

    const uint32_t n_vecs = K / 8;
    dim3 grid(M, (n_vecs + kThreads - 1) / kThreads);
    LaunchKernel(grid, kThreads, device.unwrap()).enable_pdl(kUsePDL)(kernel, params);
  }
};

}  // namespace sglang
