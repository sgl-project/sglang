// Demo kernel for live_update_cuda_graph_newso: an independently built
// SiLU-and-mul. Same ABI as sglang::act_and_mul_kernel (one ActivationParams by
// value) and the same host launch rule (256 threads, ceil(N * H / vec / 256)
// blocks), so captured nodes can be repointed at it. The body is a different
// implementation: a scalar grid-stride loop, correct for any grid/block.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/activation.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <limits>

namespace sglang {
namespace live_update_demo {

// Byte-for-byte the layout of sglang::ActivationParams.
struct ActivationParams {
  const void *__restrict__ input;
  void *__restrict__ out;
  uint32_t hidden_dim;
  uint32_t num_tokens;
  const int32_t *__restrict__ expert_ids;
  uint32_t expert_step;
  float clamp_limit;
  const int32_t *__restrict__ sorted_token_ids;
  const int32_t *__restrict__ num_tokens_post_padded;
  uint32_t num_valid_tokens;
};

// Launches of the kernel below (one increment per grid), readable from the
// host.
__device__ unsigned long long g_launches = 0;

template <typename T, bool kUsePDL>
__global__ void
newso_silu_and_mul_kernel(const __grid_constant__ ActivationParams params) {
  using namespace device;
  if (blockIdx.x == 0 && threadIdx.x == 0)
    atomicAdd(&g_launches, 1ull); // own buffer: no producer dependency
  const uint64_t hidden = params.hidden_dim;
  const uint64_t total = static_cast<uint64_t>(params.num_tokens) * hidden;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  const auto *input = static_cast<const T *>(params.input);
  auto *out = static_cast<T *>(params.out);
  PDLWaitPrimary<kUsePDL>();
  for (uint64_t i =
           static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total; i += stride) {
    const uint64_t token = i / hidden;
    const uint64_t col = i - token * hidden;
    const float gate = device::cast<fp32_t>(input[token * 2 * hidden + col]);
    const float up =
        device::cast<fp32_t>(input[token * 2 * hidden + hidden + col]);
    out[i] = device::cast<T>(device::activation::silu<true>(gate) * up);
  }
  PDLTriggerSecondary<kUsePDL>();
}

template <typename T, bool kUsePDL> struct NewSilu {
  static constexpr auto kVecSize = device::kMaxVecBytes / sizeof(T);
  static constexpr auto kBlockSize = 256u;

  static void run(const tvm::ffi::TensorView input,
                  const tvm::ffi::TensorView out) {
    using namespace host;
    auto N = SymbolicSize{"num_tokens"};
    auto D_in = SymbolicSize{"input_width"};
    auto D_out = SymbolicSize{"output_width"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();
    TensorMatcher({N, D_out}).with_dtype<T>().with_device(device_).verify(out);
    TensorMatcher({N, D_in}).with_dtype<T>().with_device(device_).verify(input);
    const auto hidden_size = static_cast<uint32_t>(D_out.unwrap());
    const auto num_tokens = static_cast<uint32_t>(N.unwrap());
    const auto device = device_.unwrap();
    if (num_tokens == 0)
      return;
    RuntimeCheck(hidden_size * 2 == D_in.unwrap(),
                 "invalid activation dimension");
    RuntimeCheck(hidden_size % kVecSize == 0,
                 "hidden size must be divisible by vector size");
    const auto num_total_items =
        static_cast<uint64_t>(num_tokens) * (hidden_size / kVecSize);
    CHECK_HOST(num_total_items * 2 <= std::numeric_limits<uint32_t>::max())
        << "too many items";
    const auto num_blocks =
        div_ceil(static_cast<uint32_t>(num_total_items), kBlockSize);
    const auto params = ActivationParams{
        .input = input.data_ptr(),
        .out = out.data_ptr(),
        .hidden_dim = hidden_size,
        .num_tokens = num_tokens,
        .expert_ids = nullptr,
        .expert_step = 1,
        .clamp_limit = 0.0f,
        .sorted_token_ids = nullptr,
        .num_tokens_post_padded = nullptr,
        .num_valid_tokens = 0,
    };
    LaunchKernel(num_blocks, kBlockSize, device)
        .enable_pdl(kUsePDL)(newso_silu_and_mul_kernel<T, kUsePDL>, params);
  }

  static int64_t launches() {
    unsigned long long v = 0;
    host::RuntimeCheck(cudaMemcpyFromSymbol(&v, g_launches, sizeof(v)) ==
                           cudaSuccess,
                       "read g_launches");
    return static_cast<int64_t>(v);
  }
};

} // namespace live_update_demo
} // namespace sglang
